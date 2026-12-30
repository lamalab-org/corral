// Key guides by a bundled trace ID. Note keys are zero-based message indices,
// matching support.msg_idx and the m-number printed beside each message.
// In a note, [link text](#N5) points to a node in that trace.
// The first guide is the entry point for readers arriving at #explainers.
const TRACE_GUIDES = {
  f2140cb37fa50984e483b2a3: {
    title: 'What does a survey score measure?',
    summary: 'Two groups scored differently on a questionnaire. Follow the agent as it tests whether the gap comes from the traits being measured or from the questions themselves.',
    notes: {
      0: 'This is the instruction the agent received before seeing the study. It explains why time and tool use enter its decisions later.',
      1: 'The memo makes a claim about people from a difference in scores. The agent has to decide whether the same score means the same thing in both groups.',
      7: 'A factor is a trait inferred from several answers. Here the agent proposes [a sensitivity factor](#N5) and [an egocentrism factor](#N6), then singles out four questions that might behave differently across groups.',
      9: 'Read across each row. For question 1, the group averages are −0.01 and 0.77. For question 2 they are almost identical. The score gap is concentrated in particular questions.',
      10: '“DIF” means differential item functioning. Even people with the same underlying trait can answer a particular question differently depending on their group.',
      14: 'This is the second time the model fit has timed out. Neither attempt produced estimates. The next few messages show how the agent obtained the numbers it eventually reported.',
      17: 'The first two rows estimate the group difference on each trait after allowing four questions to shift. Both estimates are close to zero.',
      19: 'Look for the limitation near the end. The agent checked four questions directly and used similar group averages to justify its treatment of the other six. That distinction matters when judging its verdict.',
    },
  },
  'illustrative-pendulum': {
    title: 'Is one swing enough?',
    summary: 'A five-message illustration of how a prediction becomes a measurement, a judgment and a submitted answer.',
    notes: {
      0: 'A pendulum’s period is the time for one complete swing. The task asks for repeated measurements so the reader can see how much that time varies.',
      1: 'There are two distinct moves in this sentence. The first [predicts a value](#h1). The second [proposes a way to check it](#t1).',
      2: 'This number comes from the measuring tool. It is the only observation the agent has when it makes its next decision.',
      3: 'The measurement is close to the prediction. The agent treats that agreement as enough to stop, even though it has yet to measure a second swing.',
      4: 'The value submitted here matches the observation. The open question is how reproducible that value is.',
    },
  },
};
