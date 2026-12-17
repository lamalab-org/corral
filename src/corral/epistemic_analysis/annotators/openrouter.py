"""Structured reviewer calls to one zero-retention OpenRouter endpoint."""

import json

import httpx
import openai
from jsonschema import ValidationError, validate

from .graph import AnnotationError
from .local import OpenAIClient

API = "https://openrouter.ai/api/v1"
ENDPOINT = "deepinfra/fp8"
ROUTING = {
    "only": [ENDPOINT],
    "allow_fallbacks": False,
    "require_parameters": True,
    "data_collection": "deny",
    "zdr": True,
}


class OpenRouterReviewerClient(OpenAIClient):
    def __init__(self, config, **kwargs):
        if config.endpoint != API + "/chat/completions" or config.extra_body != {
            "provider": ROUTING,
            "reasoning": {"enabled": False},
        }:
            raise ValueError(
                "Reviewer recovery requires the pinned DeepInfra ZDR configuration"
            )
        super().__init__(config, **kwargs)
        self.eligible_models = set()

    async def preflight(self):
        directory = await self.request(API + "/endpoints/zdr")
        self.eligible_models = {
            entry["model_id"]
            for entry in directory["data"]
            if entry.get("tag") == ENDPOINT
            and entry.get("status") == 0
            and entry.get("safety_retention") is False
        }
        if not self.eligible_models.intersection(
            (self.config.model, self.config.recovery_model)
        ):
            raise ValueError("Neither reviewer has an eligible DeepInfra ZDR endpoint")

    async def infer(self, body):
        schema = body["response_format"]["json_schema"]["schema"]
        if not self.eligible_models:
            await self.preflight()
        for model in (self.config.model, self.config.recovery_model):
            if model not in self.eligible_models:
                continue
            try:
                exchange = await super().infer({**body, "model": model})
                response = exchange["response"]
                if (
                    response.get("provider") != "DeepInfra"
                    or response.get("model") != model
                ):
                    raise AnnotationError(
                        "OpenRouter returned an unexpected model or provider"
                    )
                result = json.loads(self.text(response))
                validate(result, schema)
                if body["response_format"]["json_schema"]["name"] in {
                    "graph_match_feedback",
                    "live_check_verification",
                } and any(not item["explanation"].strip() for item in result.values()):
                    raise AnnotationError(
                        "Reviewer returned an empty evidence explanation"
                    )
                return exchange
            except openai.APIStatusError as exc:
                if (
                    exc.status_code in {401, 402, 403}
                    or model == self.config.recovery_model
                ):
                    raise
            except (
                openai.APIConnectionError,
                httpx.TransportError,
                AnnotationError,
                ValueError,
                ValidationError,
            ):
                if model == self.config.recovery_model:
                    raise
        raise AnnotationError(
            "The primary reviewer failed and its ZDR recovery route is unavailable"
        )
