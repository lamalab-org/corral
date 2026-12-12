-- Benchmark catalog integrity check for a freshly restored database.
-- These 48 IDs cover every step of the reference routes for levels 2 and 3.
-- Template 70274 is also guarded: its fingerprint hash
-- collides with 1914400, but its distinct N-methyl constraint must survive.
-- MD5 here detects definition drift; it is not a security/authenticity check.
-- Regenerate the expected hashes deliberately when benchmark definitions change.
\set ON_ERROR_STOP on

DO $catalog$
DECLARE
    invalid_ids integer[];
BEGIN
    WITH expected (reaction_id, mapped_rxn_md5, retro_smarts_md5) AS (
        VALUES
            (140, '8a29907c4554af19896a702912750bc5', '072461ed9fd6735f4166c47ef97545e5'),
            (152, 'd3c2f1478e630eee3c01f3d1c34db5f8', '29f70d39db4239aa866a3700f51ac91d'),
            (177, '0d74c11232fed54f6d24e44ee5fbea7d', '0d4872f072dfc956ee1502bb1e9d3aed'),
            (279, '90d455a2ca658764a6a7ba5a5a237b2a', 'f0748482953faba770289c652c6c6e52'),
            (408, 'e997f3488be8d7bd9c3809ca843a01fc', '6b66681f05935f89743f35cb0664e452'),
            (479, '417d7a74fcf824c481278bcadc5cbf0c', 'c7c046082d98ac9f26ba3dfb1b19a794'),
            (733, '8c5a053a5151ff40b142c822a85cefae', '627845b7eb90224d561b31faf6b82b44'),
            (809, '66d77be2b85b5593207aeb64603d21b5', 'b10a0685abae4cfbbfe0fb2e94b33ba2'),
            (913, '1de48ce7cea911355fab8275c18b227d', 'e3ef90f7647b04641fa42e4536388810'),
            (1745, 'bed87cf7f7ea974415741bf47a9526a5', 'd805fdc6c6a11b5e4cb0d28fdea36c55'),
            (2270, '310aa3a09b37d19040698bb8a211c612', '1c0e588ead4993eb6472daac10e337e2'),
            (2895, '23f2fbd63a70255c87272e7635ccb8fa', '6a98b72dfe029ad5baa53f77f63b5811'),
            (4324, '5f503a2bc91a5bdaa80158101c961ec8', '3dd94ffa468ff72a310571003ade3abd'),
            (8515, '85fbf9140143549c8a5b6172bc917624', 'acbaa4da02434c73f160197bae0ce76c'),
            (13161, '3a707d79190bac2f1aa416e1a6b1c36f', '9c84e57a9953f761943b50d8bd53f1c9'),
            (20810, '38715e19cad9675c829ce14338b19c68', '3d8a768446a0bbe6efcd7176d206bf38'),
            (29646, '47b53f02f9a14b8993e6edd8812fd65d', '7896df91b4dd04dfad11c7d16e17bbbc'),
            (32251, '0aa97b3e4276c4903ae67ac268cd535a', 'e75a325f63dffde39ca18add3b6d3052'),
            (44599, '7ff95712da259f2f5b263536e87cda97', '54eba592dd45d85d642813cd983f8c0e'),
            (70274, '10ea39f3792e8c1487f610a5749cbc79', 'd0bad65132f8476e02e6e56e18067736'),
            (71001, '34f9984fc65d230894a7a8ecc14c9eb8', '4b904530dbfce1b18d24dbea3a6b9540'),
            (74054, 'ef53363d6b43db56e7d52f71150ae7c4', 'd6efe2ae20be56356cafc900cc07c8de'),
            (89471, '170b4b2085620351efcdd231b75de62c', 'e53fb2ccf01ee14c12aff76fcdf9a483'),
            (91372, 'a87e4ec82eda5187b07b09af418e770c', 'd0f69dee1057f6d34228858d9a6495a7'),
            (127119, '3118c5bd75e9fb9c865143e3631831db', '898d74bc414a153dbe44e6a09986ca98'),
            (149040, '9629da1a582048d2e6c2709f97c07df1', '0e0dee41b764e7855b322811315ee9de'),
            (178068, '0ca2eeb74bda791c01d3b450fdd6d537', '30e6dc85a87ce5863344482048a1c85e'),
            (194171, '2d6019fcbb8581c3504161fc5c9cd1b3', 'b3d9ebd8b4a7b4e5dd75dfcf297571a9'),
            (294717, '74c853837d3556c80e6c23e9ff6fa9aa', '50bfb4ee5e582376879337c452591c82'),
            (324324, '159cb814f8bbb4b5dfe205ac9b733a8f', '619ce533d759ea0cad390cbc8c902e85'),
            (401532, 'be850e97939bb789dcd91e71a954cac5', '51f476b5f07c330f9f5cca19a8b803a3'),
            (485553, '9a7a855d2a0153d5872293d5e9529688', '8144db6b55df7d8062da5bc61083371d'),
            (1679747, 'e37ea68c0e149e158d8d75dbff1fcd7b', 'b7b07ff25303295e28177d9a7765695e'),
            (1914384, '65e68612cdf5c29f2ad8986d1160ec52', '068da1aaf270360c964bc93c3b6e9ab0'),
            (1914385, '1cdf1330791e9afb6db89d1e371e98d5', '4d1d01e4ff83e6118282f1eff13d888b'),
            (1914386, 'b90b220ef3ddd4e5ed4a5dfe18789b71', 'ee86589d9957cce6ddcfca762805865d'),
            (1914389, '8c327bfd552078112a058b077074c465', 'eb9149251014984abe1121149826ab40'),
            (1914390, '57e23d9c61c036b6a0d2260bd8dbd097', '046c2271c1cba661184f09a4b82d9e91'),
            (1914391, '11f4decb62c4acdeae375e9b11664a48', '1280b6d13ce58c82a3f03ec5921784df'),
            (1914393, '72078efddc98f1393926d45d5407743c', '1177d0f0adc0766888dd646ba009eb6a'),
            (1914394, '6b1029e9045a526a2d2a0d7abb067ffb', '331d09b6e7d0429b8401477898300562'),
            (1914395, '45687d53f9108c7a8cee14a3a46fbf76', '0cf965966ec8e99103f9458c52c27d87'),
            (1914396, '242645b4c71490c7801b73e9615c9b15', '2c4e4a4210d16ab30c59b3aaee638beb'),
            (1914397, '9ccbdcc8bb55ce18ce1d5ecea6370c92', 'ad61dd5bee5d8c53ba441d3f3a112ac4'),
            (1914398, '08a1eff1b272713eec96a29a6c497418', '6e0865a51521b61370399e4c0f31a678'),
            (1914399, 'e4c3f2d6c8786b270f59633fd0e75e39', '7ede3298983d35cc7c881687408cbc59'),
            (1914400, '6c033a09321800c97953e609fc6f2d16', '822781184929db7036f05b3b0fbfb852'),
            (1914401, 'e10d14ddcbb3ea74fd6e8d84504ed5a6', '6eac255a568d23e643c62625141876fd'),
            (1914402, 'b69521ab33c2cafdeb9d91413586c92f', '014252f4ce456e3bccf14bba4d04b8b3')
    )
    SELECT array_agg(e.reaction_id ORDER BY e.reaction_id)
    INTO invalid_ids
    FROM expected e
    LEFT JOIN public.reactions r USING (reaction_id)
    WHERE r.reaction_id IS NULL
       OR md5(r.mapped_rxn) IS DISTINCT FROM e.mapped_rxn_md5
       OR md5(r.retro_smarts_template) IS DISTINCT FROM e.retro_smarts_md5
       OR NULLIF(btrim(r.template_hash), '') IS NULL
       OR NULLIF(btrim(r.canonical_smarts_template), '') IS NULL
       OR NULLIF(btrim(r.product_smiles), '') IS NULL
       OR NULLIF(btrim(r.reactant_smiles), '') IS NULL
       OR r.product_qmol IS NULL
       OR r.reactant_qmol IS NULL
       OR r.product_pattern_fp IS NULL
       OR r.reactant_pattern_fp IS NULL;

    IF invalid_ids IS NOT NULL THEN
        RAISE EXCEPTION 'Benchmark catalog templates missing or inconsistent: %', invalid_ids;
    END IF;

    RAISE NOTICE 'Verified 48 benchmark templates and preserved Boc template 70274.';
END
$catalog$;
