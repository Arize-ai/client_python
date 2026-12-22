# Changelog

## [8.72.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.71.0...arize-python-sdk/v8.72.0) (2026-12-22)


### 🎁 New Features

* **api:** promote Projects REST operations to stable ([#100188](https://github.com/Arize-ai/arize/issues/100188)) ([f2234de](https://github.com/Arize-ai/arize/commit/f2234dea64b4ae4aeb700345eb9917f74b377682))
* **sdk:** split span deletes into delete-by-IDs and delete-by-time-range calls ([#99131](https://github.com/Arize-ai/arize/issues/99131)) 
* **sdk:** promote unified Integrations client methods to Stable ([#99411](https://github.com/Arize-ai/arize/issues/99411)) ([40ff2f7](https://github.com/Arize-ai/arize/commit/40ff2f73433331bfe6d346ee72f9b32f9c0bbe95))
* **sdk:** split span deletes into delete-by-IDs and delete-by-time-range calls ([#99131](https://github.com/Arize-ai/arize/issues/99131)) ([f49fa9d](https://github.com/Arize-ai/arize/commit/f49fa9d45483ce398b9f6142317d058c9103a0d1))


### 🐛 Bug Fixes

* **spaces:** [1/5] correct nullability and gradient pattern in Space schema ([#99781](https://github.com/Arize-ai/arize/issues/99781)) ([a29183e](https://github.com/Arize-ai/arize/commit/a29183e79377c0f34742cf54d6e238171d2fe7a3))
* **spaces:** [2/5] align add-user errors and PATCH contracts ([#99782](https://github.com/Arize-ai/arize/issues/99782)) ([e7394b8](https://github.com/Arize-ai/arize/commit/e7394b8e14e70d2ad0ad5c9244400c160aafb2a1))

## [8.71.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.70.0...arize-python-sdk/v8.71.0) (2026-12-16)


### 🎁 New Features

* **integrations:** add `client.integrations.test` to test a saved LLM integration by name or ID. Provider failures are returned in `result.success` and `result.error_message`, including HTTP 200 failures. ([#98829](https://github.com/Arize-ai/arize/pull/98829)) ([acd476c](https://github.com/Arize-ai/arize/commit/acd476c7c530fc6ec93235a3d3dd33052398f5ee))
* **integrations:** add `create_evaluator` and `update_evaluator` for remote evaluators. Use `IntegrationType.EVALUATOR` to list them; these SDK methods remain beta. ([#98839](https://github.com/Arize-ai/arize/pull/98839)) ([158ae59](https://github.com/Arize-ai/arize/commit/158ae5913aecc9aaa5fe00beb982dede1d1f9cfc))
* **integrations:** support custom OAuth token-request headers and expose `has_token_headers` on read. Omitting headers when replacing the OAuth auth block clears the saved headers. ([#98395](https://github.com/Arize-ai/arize/pull/98395)) ([b76e2a9](https://github.com/Arize-ai/arize/commit/b76e2a9e42c64ee3684a04f767c4559d6b3b7fca))
* **api keys:** add `EXPIRED` status and filtering. With the updated API, the default `ACTIVE` filter excludes expired keys; revoked keys remain `REVOKED`. ([#98851](https://github.com/Arize-ai/arize/pull/98851)) ([0b90179](https://github.com/Arize-ai/arize/commit/0b901790b3083505127d982a2c73caa0ba6a8a8c))

### 🐛 Bug Fixes

* **protobuf:** allow protobuf 7 with the dependency range `protobuf>=4.21.0,<8`. ([#99541](https://github.com/Arize-ai/arize/pull/99541)) ([8eab4ad](https://github.com/Arize-ai/arize/commit/8eab4adfe2749200f92468fa1274ec210cb1ae82))
* **integrations:** update generated pagination models to match the API's null `next_cursor` on the last page. ([#98835](https://github.com/Arize-ai/arize/pull/98835)) ([a82854a](https://github.com/Arize-ai/arize/commit/a82854ada0982855c9d880b3e50e971ca25aec2a))

### Documentation

* **integrations:** update the generated reference for stable REST Integrations. Python convenience methods still carry beta markers. ([#98841](https://github.com/Arize-ai/arize/pull/98841)) ([3c0ee5c](https://github.com/Arize-ai/arize/commit/3c0ee5c8aadef066558da2d2ccb04162e281e6be))
* **roles:** document custom-role plan requirements for role, role-binding, space-user and service-key writes, and align generated 403 response models. ([#98567](https://github.com/Arize-ai/arize/pull/98567)) ([048ee10](https://github.com/Arize-ai/arize/commit/048ee10edc25d61b613e127766dc82f188d14eff))

## [8.70.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.69.0...arize-python-sdk/v8.70.0) (2026-12-10)


### ⚠️ BREAKING CHANGES

* **integrations:** `client.ai_integrations` is removed. Use `client.integrations`, which manages both LLM and agent integrations. See the [Integrations docs](https://arize.com/docs/api-clients/python/version-8/client-resources/integrations) for how to switch. ([#98637](https://github.com/Arize-ai/arize/pull/98637)) ([9418035](https://github.com/Arize-ai/arize/commit/9418035273ebdd492530a3468ed673dacb7918a2))

  ```python
  from arize.integrations.types import IntegrationType

  client.integrations.create_openai_llm_integration(name="my-openai", api_key="sk-...")
  client.integrations.get(integration="my-openai", integration_type=IntegrationType.LLM)
  ```


### 🎁 New Features

* **resource restrictions:** list, restrict, and unrestrict are now stable ([#98689](https://github.com/Arize-ai/arize/pull/98689)) ([756684a](https://github.com/Arize-ai/arize/commit/756684af0608b22303d8131b61c733aeebd07309))
* **status:** promoted Alignment, Dashboards, Datasets, Entity tags, Evaluator templates, Experiments, Integrations, Monitors, Tags, and Webhooks from alpha to beta. ([#98389](https://github.com/Arize-ai/arize/pull/98389)) ([4eadecb](https://github.com/Arize-ai/arize/commit/4eadecbcee3c2706f9bf145a2be57f944b4a3ac8))
* **projects:** list takes `project_type` to filter by `APPLICATION`, `HARNESS`, or `EXPERIMENT`. ([#98353](https://github.com/Arize-ai/arize/pull/98353)) ([cd5002a](https://github.com/Arize-ai/arize/commit/cd5002a20eb92067939d7f33e000ada7d4d851bb))
* **spaces:** new alpha `client.spaces.list_users` lists a space's users and the roles that give them access. ([#73418](https://github.com/Arize-ai/arize/pull/73418)) ([fcd0fbf](https://github.com/Arize-ai/arize/commit/fcd0fbf28bf4e8558bb49a89c81f36fa388fb6b9))
* **role bindings:** bindings now support `PROMPT` resources. Pass the prompt's global ID as `resource_id`. ([#97928](https://github.com/Arize-ai/arize/pull/97928)) ([4e3e36d](https://github.com/Arize-ai/arize/commit/4e3e36dc21d7352352082e4d9fa42e55e4fb9b62))


## [8.69.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.68.0...arize-python-sdk/v8.69.0) (2026-12-07)


### 🎁 New Features

* **alignment tasks:** add the alignment sub-client to create, get and list alignment tasks, and to create and list alignment runs.([#97675](https://github.com/Arize-ai/arize/issues/97675)) ([2dc4783](https://github.com/Arize-ai/arize/commit/2dc478343280eda28d8b1a75e16d521af896f68e))

## [8.68.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.67.0...arize-python-sdk/v8.68.0) (2026-12-03)


### 🎁 New Features

* **integrations:** add Azure OpenAI provider. ([#97643](https://github.com/Arize-ai/arize/issues/97643)) ([8484f91](https://github.com/Arize-ai/arize/commit/8484f91abc13bc76b7d3eada874f0f279dd818cb))
* **integrations:** add client certificates (mTLS) on custom LLM integrations. ([#96263](https://github.com/Arize-ai/arize/issues/96263)) ([33bd80c](https://github.com/Arize-ai/arize/commit/33bd80c2e25ea3eb72ac0b25053242c9ab8e3d20))
* **tasks:** Decision Judge tasks can target dataset experiments: `POST /v2/tasks` accepts `dataset_id` with required `experiment_ids`. `POST /v2/tasks/:id/trigger` now returns 422 if `experiment_ids` is sent for a project-based task. ([#94383](https://github.com/Arize-ai/arize/issues/94383)) ([478a347](https://github.com/Arize-ai/arize/commit/478a34718e99e62d776776c144d31d7fcf9a3b41))
* **roles:** roles are promoted to stable. ([#96915](https://github.com/Arize-ai/arize/issues/96915)) ([6603e83](https://github.com/Arize-ai/arize/commit/6603e832b7ea2d2b6d6623ebcc1e180eb3ff3a33))

### 🐛 Bug Fixes

* **restricted-resources:** list visibility is now applied in SQL, so pages are full and `has_more` is accurate. Cursors no longer leak IDs of hidden resources. ([#97362](https://github.com/Arize-ai/arize/issues/97362)) ([de2bd66](https://github.com/Arize-ai/arize/commit/de2bd6693f7c7f60bec93010cc522f9af13f0b9f))
* **spans:** synchronous span delete is now time-bounded. It returns `completed: false` with confirmed IDs when the time limit is hit, and 422 when a request exceeds 128 intervals. ([#97199](https://github.com/Arize-ai/arize/issues/97199)) ([4eb50e4](https://github.com/Arize-ai/arize/commit/4eb50e43729c7f052ff9d3d365c2eaea65008f8f))
* **enums:** responses no longer fail when the server adds a new enum value. Unfamiliar values are plain `str`, so `.value` is not available on them. ([#97264](https://github.com/Arize-ai/arize/issues/97264)) ([dcb95c1](https://github.com/Arize-ai/arize/commit/dcb95c1654c2e55312fc33856e439eba6b0ef297))

## [8.67.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.66.0...arize-python-sdk/v8.67.0) (2026-11-30)


### 🎁 New Features

* **dashboard:** add `client.dashboards` for managing dashboards and their widgets: list, create, get, update, and delete dashboards, plus the same operations on widgets within a dashboard ([#95851](https://github.com/Arize-ai/arize/issues/95851)) ([8129edc](https://github.com/Arize-ai/arize/commit/8129edc63e281e1c7885176cb79ea8286f9925ef))
* **openapi:** declare PARTIAL_COMPLETED task run status ([#96554](https://github.com/Arize-ai/arize/issues/96554)) ([a141dc8](https://github.com/Arize-ai/arize/commit/a141dc86cd39cff5a1e656f15e2a62daf0e7cd84))


### ⚠️ BREAKING CHANGES

**Warning:** `client.integrations.create_llm` and `client.integrations.update_llm` are removed. Existing calls to either method raise `AttributeError` after upgrading.

* **integrations:** replace the generic `create_llm` and `update_llm` with provider-specific methods ([#96455](https://github.com/Arize-ai/arize/issues/96455)) ([c0aebba](https://github.com/Arize-ai/arize/commit/c0aebbaa1077dfe857f321889c6b87c5e1dd18c0))

  **What changed:** each of the 14 supported LLM providers now has its own `create_<provider>_llm_integration` and `update_<provider>_llm_integration` method. Provider fields are passed directly as arguments instead of through a generic config object.

  **Migration:**
  - Replace `create_llm(...)` with the method for your provider, for example `create_openai_llm_integration(...)` or `create_anthropic_llm_integration(...)`, and pass its fields directly.
  - Replace `update_llm(...)` the same way. If you don't know an existing integration's provider, call `get` first and use its provider to pick the update method.
  - Supported providers: OpenAI, Anthropic, Gemini, AWS Bedrock, Custom, Vertex AI, NVIDIA NIM, LiteLLM, Fireworks, Together AI, DeepSeek, TypesafeAI, Perplexity, Cloudflare.

  **Stricter validation:** the integrations endpoints now reject blank credentials and URLs on create and update. They also reject clearing the API key of a provider that requires one. Custom and NVIDIA NIM still allow explicitly clearing the API key.

## [8.66.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.65.0...arize-python-sdk/v8.66.0) (2026-11-23)


### 🎁 New Features

* **Evaluators:** List available evaluator templates. ([#95844](https://github.com/Arize-ai/arize/issues/95844)) ([0cd77d8](https://github.com/Arize-ai/arize/commit/0cd77d8f58e74dcf877f308f5ae25f3d8df303ad))


### 🐛 Bug Fixes

* **Service keys:** Create Account Admin service keys without assigning organizations or spaces. ([#95789](https://github.com/Arize-ai/arize/issues/95789)) ([50a9454](https://github.com/Arize-ai/arize/commit/50a94545d56186833c7c65268c3cd00250cc4dce))

## [8.65.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.64.0...arize-python-sdk/v8.65.0) (2026-11-17)


### 🎁 New Features

* **tasks:** run multiple custom code evaluators in one task ([#94595](https://github.com/Arize-ai/arize/issues/94595)) ([5e2ec92](https://github.com/Arize-ai/arize/commit/5e2ec92c1ff1f249831e4007ca2c936fcbd5d7a1))
* **auth:** present client certificates for mTLS ingress ([#95034](https://github.com/Arize-ai/arize/issues/95034)) ([2f23e25](https://github.com/Arize-ai/arize/commit/2f23e2578effd1e6870eb4a5e3b975e34582ab1d))
* **regions:** limit public regions to US, EU, and CA ([#95401](https://github.com/Arize-ai/arize/issues/95401)) ([29c73f5](https://github.com/Arize-ai/arize/commit/29c73f5df15056f62040a6b44b366d4e01a05487))


### 🐛 Bug Fixes

* **docs:** repoint broken docs links to live pages ([#94716](https://github.com/Arize-ai/arize/issues/94716)) ([c69daf1](https://github.com/Arize-ai/arize/commit/c69daf15bd84fc6086637a40a5d477d2ade039ca))

## [8.64.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.63.0...arize-python-sdk/v8.64.0) (2026-11-06)


### 🎁 New Features

* **saml:** add support for SAML identity providers ([#90457](https://github.com/Arize-ai/arize/issues/90457)) ([1c0aede](https://github.com/Arize-ai/arize/commit/1c0aedea1f537d1fde66f185b307d8ab9572ac7f))
* **saml:** add support for SAML role mappings ([#90458](https://github.com/Arize-ai/arize/issues/90458)) ([b88835c](https://github.com/Arize-ai/arize/commit/b88835cfade6925d6ee86bac9f046466442da228))
* **integrations:** support Decision Judge boolean question thresholds ([#93791](https://github.com/Arize-ai/arize/issues/93791)) ([ff568a5](https://github.com/Arize-ai/arize/commit/ff568a562c718f099db244616cc6653d26f2418a))

## [8.63.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.62.0...arize-python-sdk/v8.63.0) (2026-11-03)


### 🎁 New Features

* **integrations:** Add deepseek support ([#93889](https://github.com/Arize-ai/arize/issues/93889)) ([b4e98a4](https://github.com/Arize-ai/arize/commit/b4e98a4be9d1dce98f1d845617118146dfa31007))

## [8.62.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.61.0...arize-python-sdk/v8.62.0) (2026-10-30)


### 🎁 New Features

* **agents:** Decision Judge evaluation tasks in the REST API and SDKs ([#92414](https://github.com/Arize-ai/arize/issues/92414)) ([f107cbd](https://github.com/Arize-ai/arize/commit/f107cbddca523094e5aa7c3afdc59393421fb69c))
* **agents:** Decision Judge evaluators in the REST API ([#92411](https://github.com/Arize-ai/arize/issues/92411)) ([a6552d6](https://github.com/Arize-ai/arize/commit/a6552d602d797b8efd9b6add4d02921c810fa70e))
* **agents:** Decision Judge evaluators and providers in the Python, Go and JS SDKs ([#92413](https://github.com/Arize-ai/arize/issues/92413)) ([0e38b79](https://github.com/Arize-ai/arize/commit/0e38b79a95cef9f1205000de6162e42ab1c21454))


### 💫 Code Refactoring

* **evals:** remove remote evaluation rollout flag ([#91083](https://github.com/Arize-ai/arize/issues/91083)) ([5f9e66b](https://github.com/Arize-ai/arize/commit/5f9e66b8b9c23a505a2979ef4b6c59694ed297ca))
* **promotion:** sync release stages with REST spec ([#92731](https://github.com/Arize-ai/arize/issues/92731)) ([a65dc2e](https://github.com/Arize-ai/arize/commit/a65dc2ee7a658f3167b6399d88fa7bb06e5faafa))

## [8.61.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.60.0...arize-python-sdk/v8.61.0) (2026-10-26)


### 🎁 New Features

* **tasks:** add ONLINE_TASK and SPACE webhook subscription sources ([#91537](https://github.com/Arize-ai/arize/issues/91537)) ([7619ff8](https://github.com/Arize-ai/arize/commit/7619ff889904c860d2682d7e675ad3e7082dbd15))


### 🐛 Bug Fixes

* **sdk:** authenticate HTTP CONNECT proxies ([#92474](https://github.com/Arize-ai/arize/issues/92474)) ([45ebcb8](https://github.com/Arize-ai/arize/commit/45ebcb886570f9170b5734ee04973be39688f082))

## [8.60.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.59.1...arize-python-sdk/v8.60.0) (2026-10-19)


### 🎁 New Features

* **spaces:** update space default settings ([#90730](https://github.com/Arize-ai/arize/issues/90730)) ([dc0cdbc](https://github.com/Arize-ai/arize/commit/dc0cdbc91df728990ccc7014beab473ef1716074))
* **audit-logs:** filter authenticated logs by operation name ([#89110](https://github.com/Arize-ai/arize/issues/89110)) ([087349e](https://github.com/Arize-ai/arize/commit/087349e0d4dafc66761453821d24661ede5c4a74))

## [8.59.1](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.59.0...arize-python-sdk/v8.59.1) (2026-10-14)


### 🐛 Bug Fixes

* **spaces:** return space organization IDs without changing filters ([#89713](https://github.com/Arize-ai/arize/issues/89713)) ([a95ed00](https://github.com/Arize-ai/arize/commit/a95ed00f704bb471428ec7b69b401567e9ce8354))
* tolerate missing fields in compatible REST responses ([#90512](https://github.com/Arize-ai/arize/issues/90512)) ([9431b24](https://github.com/Arize-ai/arize/commit/9431b24918a9d19787b4283962e91415d79f84d4))

## [8.59.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.58.0...arize-python-sdk/v8.59.0) (2026-10-12)


### 🎁 New Features

* adding preview truncation to list spans ([#89694](https://github.com/Arize-ai/arize/issues/89694)) ([71202f9](https://github.com/Arize-ai/arize/commit/71202f9163d0d1466cec70bb6d64bb8f23e47c85))


### 🐛 Bug Fixes

* route create by row count and payload size ([#87806](https://github.com/Arize-ai/arize/issues/87806)) ([7b70dab](https://github.com/Arize-ai/arize/commit/7b70dabcf512e8160d0ceea7381b408206592d42))

## [8.58.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.57.1...arize-python-sdk/v8.58.0) (2026-10-07)


### 🎁 New Features

* **api-keys:** return bot_user on GET /v2/api-keys ([#85776](https://github.com/Arize-ai/arize/issues/85776)) ([110f231](https://github.com/Arize-ai/arize/commit/110f23120e1e3f253c9f409bad26c65e5b472844))


### 🐛 Bug Fixes

* **spans:** add DECISION to SpanKind so decision spans deserialize ([#89880](https://github.com/Arize-ai/arize/issues/89880)) ([3db8f51](https://github.com/Arize-ai/arize/commit/3db8f512b899441fc6c518e64425b8d8e4d4df94))

## [8.57.1](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.57.0...arize-python-sdk/v8.57.1) (2026-10-05)


### 🐛 Bug Fixes

* reject NaN/Infinity JSON at the source and give a clear server error ([#86288](https://github.com/Arize-ai/arize/issues/86288)) ([95d36f8](https://github.com/Arize-ai/arize/commit/95d36f85286efe876fbad0f15a33078850a803de))
* **webhooks:** add to_df to webhook list responses ([#88975](https://github.com/Arize-ai/arize/issues/88975)) ([3f9be8b](https://github.com/Arize-ai/arize/commit/3f9be8be687e66400db7a42f3d7023456989f7b9))


### ❔ Miscellaneous Chores

* require README updates for new public Python SDK surface ([#89405](https://github.com/Arize-ai/arize/issues/89405)) ([1c040fe](https://github.com/Arize-ai/arize/commit/1c040febbdb6491d0c876607641b3f1bd3214413))

## [8.57.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.56.0...arize-python-sdk/v8.57.0) (2026-09-29)


### 🎁 New Features

* **datasets:** adding complex filter queries to list dataset examples ([#88160](https://github.com/Arize-ai/arize/issues/88160)) ([8d44e41](https://github.com/Arize-ai/arize/commit/8d44e41497a481d09a984d103fd4809a44d34a04))
* **experiments:** adding complex filter queries to list experiment runs ([#87925](https://github.com/Arize-ai/arize/issues/87925)) ([49b812a](https://github.com/Arize-ai/arize/commit/49b812a1adf4a90fa167609e9215f871c3c48ba2))


### 🐛 Bug Fixes

* **upload:** fixed uploads failing when record batches with large or variably-sized rows exceeded the server's size limit ([#87804](https://github.com/Arize-ai/arize/issues/87804)) ([c9f67d9](https://github.com/Arize-ai/arize/commit/c9f67d93e7d6b0bbf053871efcab8450e5a3bc08))

## [8.56.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.55.0...arize-python-sdk/v8.56.0) (2026-09-25)


### 🎁 New Features

* **datasets & experiments:** accept Parquet/Arrow file paths in `create()`, streamed so large files don't need to fit in memory ([#87938](https://github.com/Arize-ai/arize/issues/87938)) ([256a4aa](https://github.com/Arize-ai/arize/commit/256a4aa084549a8a3aaf01806d227c2a673948bb))

## [8.55.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.54.0...arize-python-sdk/v8.55.0) (2026-09-22)


### 🎁 New Features

* **integrations:** OAuth 2.0 client credentials for custom endpoints ([#86343](https://github.com/Arize-ai/arize/issues/86343)) ([0822632](https://github.com/Arize-ai/arize/commit/0822632f73cd70545c69c5baef0038f7fae4fbc4))
* **integrations:** Together AI support in the hand-written integration subclients ([#87636](https://github.com/Arize-ai/arize/issues/87636)) ([01a4555](https://github.com/Arize-ai/arize/commit/01a4555549a4cbd9a287f624373a6b924dc7f7bc))


### 🐛 Bug Fixes

* **experiments:** populate operational metrics on SDK-run experiments ([#87008](https://github.com/Arize-ai/arize/issues/87008)) ([802f346](https://github.com/Arize-ai/arize/commit/802f346ef905e14eaa3fcc4f93fb6c07ca58057c))


### 📚 Documentation

* **role-bindings:** document that user_id is a service key's bot user ([#85760](https://github.com/Arize-ai/arize/issues/85760)) ([8e8ccc8](https://github.com/Arize-ai/arize/commit/8e8ccc82c19f281a9f7f18d6ee02d8d6951256a2))

## [8.54.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.53.0...arize-python-sdk/v8.54.0) (2026-09-17)


### 🎁 New Features

* **integrations:** fireworks support in the hand-written integration subclients ([#86647](https://github.com/Arize-ai/arize/issues/86647)) ([c1311a6](https://github.com/Arize-ai/arize/commit/c1311a6d7ade406f95648b8e12b99a0182c68d4e))
* **webhooks:** Add full support for webhooks ([#86719](https://github.com/Arize-ai/arize/issues/86719)) ([61c3b44](https://github.com/Arize-ai/arize/commit/61c3b443cd849152019486a323249bb126ef1914)), closes [#86680](https://github.com/Arize-ai/arize/issues/86680)


### 🐛 Bug Fixes

* align SDK stage label, remove dead code ([#86595](https://github.com/Arize-ai/arize/issues/86595)) ([4f4941d](https://github.com/Arize-ai/arize/commit/4f4941d85f9062e1649eff6ce33447d0f07824fc))

## [8.53.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.52.1...arize-python-sdk/v8.53.0) (2026-09-11)


### 🎁 New Features

* **spans:** sample traces server-side on export ([#84676](https://github.com/Arize-ai/arize/issues/84676)) ([2c7d620](https://github.com/Arize-ai/arize/commit/2c7d620aa19fb57a9ac8b5f843924d10900caf60))


### 🐛 Bug Fixes

* **dataset-examples:** normalize Flight dataset example values ([#86118](https://github.com/Arize-ai/arize/issues/86118)) ([3b72270](https://github.com/Arize-ai/arize/commit/3b72270bc7aad5d0e33d7d14ac40b2dc25a02820)), closes [#85972](https://github.com/Arize-ai/arize/issues/85972)

## [8.52.1](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.52.0...arize-python-sdk/v8.52.1) (2026-09-10)


### 🐛 Bug Fixes

* **users:** Remove is_developer from user creation ([#85680](https://github.com/Arize-ai/arize/issues/85680)) ([5b342c3](https://github.com/Arize-ai/arize/commit/5b342c38e48cf2540a968e1fefc04725a8761352))

## [8.52.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.51.0...arize-python-sdk/v8.52.0) (2026-09-09)


### 🎁 New Features

* **traces:** Add trace and session record support in annotation queues ([#85832](https://github.com/Arize-ai/arize/issues/85832)) ([567c045](https://github.com/Arize-ai/arize/commit/567c04561f57bad6453f251bd77df11fb76a5b9e))
* **evaluators:** Add remote evaluator support ([#82177](https://github.com/Arize-ai/arize/issues/82177)) ([60f587b](https://github.com/Arize-ai/arize/commit/60f587bbad2fe01871fc5af53fb60673e141799d))

## [8.51.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.50.0...arize-python-sdk/v8.51.0) (2026-09-02)


### 🎁 New Features

* **annotations:** Add Python SDK support for session annotations ([#84866](https://github.com/Arize-ai/arize/issues/84866)) ([b152c30](https://github.com/Arize-ai/arize/commit/b152c307f1ad21d14258002f5f787a89ac036874))
* **dashboards:** add dashboard resource restrictions API (needs [#84566](https://github.com/Arize-ai/arize/issues/84566)) ([#84567](https://github.com/Arize-ai/arize/issues/84567)) ([ebd3224](https://github.com/Arize-ai/arize/commit/ebd32248bd2578948f45b165a31111f4c293aef1))
* **datasets:** implement lazy per-segment loading with bounded memory ([#85400](https://github.com/Arize-ai/arize/issues/85400)) ([42cf544](https://github.com/Arize-ai/arize/commit/42cf544c4931eceb62fe707fa0f9f849b582c134))
* **litellm:** register provider across proto and typescript enums ([#83852](https://github.com/Arize-ai/arize/issues/83852)) ([232b0e5](https://github.com/Arize-ai/arize/commit/232b0e50f20c354bb206feaead27c1f20fc9de74))
* **evaluators:** add evaluators.delete_versions ([#84971](https://github.com/Arize-ai/arize/issues/84971)) ([d1b403b](https://github.com/Arize-ai/arize/commit/d1b403b0b4f18f1899e39542e32c743e4e1085d8))
* **tasks:** surface MSQ task fields in python/go/ts SDKs [[#66636](https://github.com/Arize-ai/arize/issues/66636) PR3/4] ([#75389](https://github.com/Arize-ai/arize/issues/75389)) ([0f59109](https://github.com/Arize-ai/arize/commit/0f591092aa5a4d73c1c8b702340289ef43e574dc))


### 🐛 Bug Fixes

* **spaces:** resolve space name to exact ID before listing resources ([#85447](https://github.com/Arize-ai/arize/issues/85447)) ([14bd977](https://github.com/Arize-ai/arize/commit/14bd97784d0296388ac30c76a15fff55832c5702))
* **users:** surface temporary_password from users.create() in Go and Python SDK ([#84885](https://github.com/Arize-ai/arize/issues/84885)) ([cab6a78](https://github.com/Arize-ai/arize/commit/cab6a78030e9d37ec41d7c6fb82fda7e4bb2bdf5))


### 🧪 Tests

* **tasks:** introduce manual dataset creation script with Dev endpoint docs ([#85084](https://github.com/Arize-ai/arize/issues/85084)) ([847e934](https://github.com/Arize-ai/arize/commit/847e934f8cc02e2abb96ad3e82614a174221d3e8))

## [8.50.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.49.0...arize-python-sdk/v8.50.0) (2026-08-26)


### 🎁 New Features

* add `connection_pool_maxsize` to ArizeClient ([#84559](https://github.com/Arize-ai/arize/issues/84559)) ([d408e1a](https://github.com/Arize-ai/arize/commit/d408e1aec31ec419ba49225f7e1b97d5452aa47d))
* **traces:** default to a branch-graph view ([#82776](https://github.com/Arize-ai/arize/issues/82776)) ([798fc79](https://github.com/Arize-ai/arize/commit/798fc7980566c711b621a5e16373b06d351a5296))


### 🐛 Bug Fixes

* **experiments:** mark experiments.run as beta prerelease endpoint ([#84561](https://github.com/Arize-ai/arize/issues/84561)) ([d28d5a6](https://github.com/Arize-ai/arize/commit/d28d5a6233d3f8c3e2194c42e21fe5df943575b1))
* **ml:** handle empty response body in ml.log + pandas 2.2 categorical compat ([#82476](https://github.com/Arize-ai/arize/issues/82476)) ([d2d7365](https://github.com/Arize-ai/arize/commit/d2d73653ebf9f8d2dbba0d3b8033355b0ba17799))

## [8.49.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.48.0...arize-python-sdk/v8.49.0) (2026-08-24)


### 🎁 New Features

* **spans:** add column projection to list spans ([#83787](https://github.com/Arize-ai/arize/issues/83787)) ([7437a5f](https://github.com/Arize-ai/arize/commit/7437a5f8ad808fbda16198a3f70ad6d5ed237db1))

### 💫 Code Refactoring

* **tasks:** remove use_function_calling_if_available; replace with required use_function_calling ([#82394](https://github.com/Arize-ai/arize/issues/82394)) ([7938126](https://github.com/Arize-ai/arize/commit/7938126f6a201ec810dd1fda7cee7e663bb2dc0d))

## [8.48.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.47.0...arize-python-sdk/v8.48.0) (2026-08-18)


### 🎁 New Features

* **traces:** add client.traces.list for /v2/traces ([#82771](https://github.com/Arize-ai/arize/issues/82771)) ([885d6c2](https://github.com/Arize-ai/arize/commit/885d6c239bdb312158a1735620f36cf2577a302a)), closes [#82765](https://github.com/Arize-ai/arize/issues/82765)

## [8.47.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.46.0...arize-python-sdk/v8.47.0) (2026-08-18)


### 🎁 New Features

* **annotation-config/annotation-queue:** promoting endpoints to stable ([#83303](https://github.com/Arize-ai/arize/issues/83303)) ([2e72879](https://github.com/Arize-ai/arize/commit/2e72879c5c4eac2285996efa6e39dfc9fa09267e))


### 🐛 Bug Fixes

*  pin transformers &lt; 4.53 to avoid global TracerProvider ([#82471](https://github.com/Arize-ai/arize/issues/82471)) ([515d46c](https://github.com/Arize-ai/arize/commit/515d46cea13285f3086d3cf758a9ab1f81fef1e8))
* **spans:** stop warning on successful annotation/evaluation updates ([#82773](https://github.com/Arize-ai/arize/issues/82773)) ([278d4b5](https://github.com/Arize-ai/arize/commit/278d4b5dc021480abc9cfac84473581b26650bcf))


### 💫 Code Refactoring

* **api-keys:** use verb-first CreatedUserApiKey and CreatedServiceApiKey [1/2] ([#83091](https://github.com/Arize-ai/arize/issues/83091)) ([d43d445](https://github.com/Arize-ai/arize/commit/d43d4458bf820c1711a13a40743d6c5ab65d5cdc))

## [8.46.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.45.0...arize-python-sdk/v8.46.0) (2026-08-10)


### 🎁 New Features

* separate task run configuration request schemas ([#82015](https://github.com/Arize-ai/arize/issues/82015)) ([1c50944](https://github.com/Arize-ai/arize/commit/1c509446aee218d9eba332d7f1d68392c3af5fb3))

## [8.45.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.44.0...arize-python-sdk/v8.45.0) (2026-08-07)


### 🎁 New Features

* **evaluations:** pin eval tasks to a specific evaluator version ([#82056](https://github.com/Arize-ai/arize/issues/82056)) ([e3778c1](https://github.com/Arize-ai/arize/commit/e3778c1bcb3e95a546972470825bd4a672311361))
* separate identity request and response schemas ([#82012](https://github.com/Arize-ai/arize/issues/82012)) ([5516255](https://github.com/Arize-ai/arize/commit/5516255a0a7e578634a281584fb6618155b96bc9))
* separate prompt and integration request schemas ([#82013](https://github.com/Arize-ai/arize/issues/82013)) ([494f3d7](https://github.com/Arize-ai/arize/commit/494f3d733bfc634b25347d0e0548e2577518c7d0))
* separate annotation and evaluator request schemas ([#82014](https://github.com/Arize-ai/arize/issues/82014)) ([cc76196](https://github.com/Arize-ai/arize/commit/cc76196e5391852a5396a75debbef5c5e469f07d))
* **spans:** add start_time/end_time to DELETE /v2/spans ([#82009](https://github.com/Arize-ai/arize/issues/82009)) ([e8f963b](https://github.com/Arize-ai/arize/commit/e8f963baf1a5cf69417891af493c814e7dbffcc1))


### 🐛 Bug Fixes

* require `classification_choices` and default `data_granularity` on the REST eval endpoint; regenerate SDKs to match ([#79714](https://github.com/Arize-ai/arize/issues/79714)) ([9bd254d](https://github.com/Arize-ai/arize/commit/9bd254d978fb5c8dd8e17fdaab23158426a694db))
* tolerate additive fields in `TaskRun` API responses, so new server fields no longer break existing clients ([#82010](https://github.com/Arize-ai/arize/issues/82010)) ([af6f709](https://github.com/Arize-ai/arize/commit/af6f709740794ad5562def8d247efcb1c8027eeb))


### 🔧 Build System

* enforce forward-compatible response generation ([#82011](https://github.com/Arize-ai/arize/issues/82011)) ([9c4efb7](https://github.com/Arize-ai/arize/commit/9c4efb7d79f44dfe3841d3d0de27fbc14378659a))

## [8.44.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.43.1...arize-python-sdk/v8.44.0) (2026-08-04)


### 🎁 New Features

* **experiments:** Enable standalone experiment creation ([#81022](https://github.com/Arize-ai/arize/issues/81022)) ([a1a11b2](https://github.com/Arize-ai/arize/commit/a1a11b212e6cb49d9dad1522afa1e08a549c6c64))
* **integrations:** add integrations subclient (llm+agent CRUD) + agent_call task support ([#79759](https://github.com/Arize-ai/arize/issues/79759)) ([9ab254a](https://github.com/Arize-ai/arize/commit/9ab254a9c086b57d7f746fb94872d7245831a3c5))

## [8.43.1](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.43.0...arize-python-sdk/v8.43.1) (2026-07-27)


### 🐛 Bug Fixes

* **ml-batch:** reject features-only production payloads that never create a model ([#80412](https://github.com/Arize-ai/arize/issues/80412)) ([0489006](https://github.com/Arize-ai/arize/commit/0489006686c88b6b8219147b71702e41de94a6f8))

## [8.43.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.42.0...arize-python-sdk/v8.43.0) (2026-07-27)


### 🎁 New Features

* **spaces:** add is_private field to space create/update ([#79702](https://github.com/Arize-ai/arize/issues/79702)) ([f2eb74b](https://github.com/Arize-ai/arize/commit/f2eb74b690231e9939a9f4da1446e349c87eed79))

## [8.42.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.41.0...arize-python-sdk/v8.42.0) (2026-07-24)


### 🎁 New Features

* **api/v2:** support agent_call run_experiment tasks via REST ([#77166](https://github.com/Arize-ai/arize/issues/77166)) ([02bda29](https://github.com/Arize-ai/arize/commit/02bda298ef96012739a8249be0ee46db848e4b83))
* Make dataset id and dataset version id nullable in the REST API experiment response schema ([#80200](https://github.com/Arize-ai/arize/issues/80200)) ([2cd9eaf](https://github.com/Arize-ai/arize/commit/2cd9eaf5c9a15fa9db3ef2c6cd2d462b077efa32))


### 🐛 Bug Fixes

* **cli:** reject CODE_EVALUATION tasks with multiple custom code evaluators ([#79880](https://github.com/Arize-ai/arize/issues/79880)) ([b10d1dd](https://github.com/Arize-ai/arize/commit/b10d1dda6549449d04b8f48681f374bd9fb9a747)), closes [#79853](https://github.com/Arize-ai/arize/issues/79853)
* **ml:** reject empty/non-finite embedding vectors before upload ([#77637](https://github.com/Arize-ai/arize/issues/77637)) ([e4a7470](https://github.com/Arize-ai/arize/commit/e4a74709db3efd98b3d0814af00b1f94bc2196c8))
* **onlinetasks:** reject CODE_EVALUATION tasks with multiple custom code ([b10d1dd](https://github.com/Arize-ai/arize/commit/b10d1dda6549449d04b8f48681f374bd9fb9a747))
* **sdk:** preserve experiment output strings from Flight ([#78959](https://github.com/Arize-ai/arize/issues/78959)) ([593c381](https://github.com/Arize-ai/arize/commit/593c381bae7c697c26f93f9048e2ff7faab33161)), closes [#78894](https://github.com/Arize-ai/arize/issues/78894)

## [8.41.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.40.0...arize-python-sdk/v8.41.0) (2026-07-22)


### 🎁 New Features

* **service-keys:** multi-space/multi-org support and custom role support — OpenAPI + Go backend ([#76038](https://github.com/Arize-ai/arize/issues/76038)) ([d6dbeb5](https://github.com/Arize-ai/arize/commit/d6dbeb5db7f0d9f1316f8b7bca5989d0570de332))


### 📚 Documentation

* **sphinx:** automate SDK v8 docs response-type listings via automodule ([#78833](https://github.com/Arize-ai/arize/issues/78833)) ([0c2ca30](https://github.com/Arize-ai/arize/commit/0c2ca30472efb862191c0cc79fa6fe558489a7ec))

## [8.40.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.39.0...arize-python-sdk/v8.40.0) (2026-07-16)

> **Minor release.** The v2 REST API standardization ([#78907](https://github.com/Arize-ai/arize/pull/78907)) is technically breaking, but **only affects endpoints/methods in `alpha` or `beta`** — all gated behind the pre-release opt-in and documented with a warning. **No stable surface changes.**

### ⚠ BREAKING CHANGES (pre-release only)

* **enums:** standardize all enum values to `SCREAMING_SNAKE_CASE` — AI integrations, prompts, evaluators, tasks, orgs, spaces, users, API keys, and roles ([#78718](https://github.com/Arize-ai/arize/issues/78718), [#78720](https://github.com/Arize-ai/arize/issues/78720), [#78721](https://github.com/Arize-ai/arize/issues/78721), [#78722](https://github.com/Arize-ai/arize/issues/78722)) ([b17b78d](https://github.com/Arize-ai/arize/commit/b17b78d6a68bf8a6e0736df251a73a9dc0c33cab))
* **types:** apply type-naming convention across dataset, org/space/user, access-control, and API-key/audit-log schemas ([#78740](https://github.com/Arize-ai/arize/issues/78740), [#79098](https://github.com/Arize-ai/arize/issues/79098), [#79101](https://github.com/Arize-ai/arize/issues/79101), [#79099](https://github.com/Arize-ai/arize/issues/79099)) ([b17b78d](https://github.com/Arize-ai/arize/commit/b17b78d6a68bf8a6e0736df251a73a9dc0c33cab))
* **openapi:** enforce verb-first `operationId` naming (`*ListResponse` → `List*Response`), incl. annotation-config & evaluator-version request schemas ([#79270](https://github.com/Arize-ai/arize/issues/79270), [#79433](https://github.com/Arize-ai/arize/issues/79433)) ([b17b78d](https://github.com/Arize-ai/arize/commit/b17b78d6a68bf8a6e0736df251a73a9dc0c33cab))
* **prompts:** `set-prompt-version-labels` now returns the full `PromptVersion` ([#79278](https://github.com/Arize-ai/arize/issues/79278)) ([b17b78d](https://github.com/Arize-ai/arize/commit/b17b78d6a68bf8a6e0736df251a73a9dc0c33cab))

### 🎁 New Features

* **api:** return `404` for list endpoints when the scoped resource is missing or inaccessible ([#79279](https://github.com/Arize-ai/arize/issues/79279)) ([b17b78d](https://github.com/Arize-ai/arize/commit/b17b78d6a68bf8a6e0736df251a73a9dc0c33cab))
* **openapi:** enforce naming conventions and extract shared nested schemas ([#79103](https://github.com/Arize-ai/arize/issues/79103)) ([b17b78d](https://github.com/Arize-ai/arize/commit/b17b78d6a68bf8a6e0736df251a73a9dc0c33cab))
* **spectral:** enforce lockstep naming and strict nested-schema lint rules ([#79280](https://github.com/Arize-ai/arize/issues/79280)) ([b17b78d](https://github.com/Arize-ai/arize/commit/b17b78d6a68bf8a6e0736df251a73a9dc0c33cab))

### 🐛 Bug Fixes

* **ci:** fix the OpenAPI lint check ([#78913](https://github.com/Arize-ai/arize/issues/78913)) ([b17b78d](https://github.com/Arize-ai/arize/commit/b17b78d6a68bf8a6e0736df251a73a9dc0c33cab))
* **openapi:** resolve follow-up gaps from the REST API audit ([#79440](https://github.com/Arize-ai/arize/issues/79440)) ([b17b78d](https://github.com/Arize-ai/arize/commit/b17b78d6a68bf8a6e0736df251a73a9dc0c33cab))

### ❔ Miscellaneous Chores

* promote pre-release stage from `alpha` to `beta` ([#78707](https://github.com/Arize-ai/arize/issues/78707)) ([b17b78d](https://github.com/Arize-ai/arize/commit/b17b78d6a68bf8a6e0736df251a73a9dc0c33cab))

---

## Migration notes — pre-release (`alpha`/`beta`) consumers only

These renames flow from the OpenAPI spec into the generated v2 REST client. **Public client method names are unchanged** (e.g. `client.tasks.list()`, `client.users.create()`) — what changed are the enum values you pass/receive and the model classes you import.

**Enum values → `SCREAMING_SNAKE_CASE`:**

| Context | Before | After |
|---|---|---|
| Role names | `"admin"`, `"member"`, `"read-only"`, `"annotator"` | `"ADMIN"`, `"MEMBER"`, `"READ_ONLY"`, `"ANNOTATOR"` |
| Role type | `"predefined"`, `"custom"` | `"PREDEFINED"`, `"CUSTOM"` |
| User status | `"active"`, `"invited"`, `"expired"` | `"ACTIVE"`, `"INVITED"`, `"EXPIRED"` |
| Invite mode | `"email_link"`, `"temporary_password"`, `"none"` | `"EMAIL_LINK"`, `"TEMPORARY_PASSWORD"`, `"NONE"` |
| API key type | `"user"`, `"service"` | `"USER"`, `"SERVICE"` |
| Task / experiment type | `"template_evaluation"`, `"llm_generation"` | `"TEMPLATE_EVALUATION"`, `"LLM_GENERATION"` |
| Input variable format | `"f_string"`, `"mustache"` | `"F_STRING"`, `"MUSTACHE"` |

⚠️ **Value change, not just casing** — API key `status`: `"deleted"` → **`"REVOKED"`**.

**Enum-class members renamed:** `InputVariableFormat.FSTRING` → `F_STRING`; `LlmProvider.OPENAI` → `OPEN_AI`; `AiIntegrationProvider.OPENAI` → `OPEN_AI`.

**Model types renamed** (if you import from `arize.<domain>.types`):

* List responses: `<Noun>ListResponse` → `List<Nouns>Response` (e.g. `UserListResponse` → `ListUsersResponse`, `TaskListResponse` → `ListTasksResponse`).
* `UserCreatedResponse` → `CreateUserResponse`; `UserUpdate` → `UpdateUserRequest`; `ApiKeyCreated` → `ApiKey`; `DatasetExampleDeleteResponse` → `DeleteDatasetExamplesResponse`.
* `BuiltinUserRoleAssignment(type="builtin", name="member")` → `PredefinedUserRole(name="MEMBER")` (type renamed, `type` discriminator dropped).
* `BaseEvaluationTaskRequestEvaluatorsInner` → `TaskEvaluatorInput`.

## [8.39.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.38.0...arize-python-sdk/v8.39.0) (2026-07-10)


### 🎁 New Features

* **resource-restrictions:** add list functionality  ([#77876](https://github.com/Arize-ai/arize/issues/77876)) ([d7b7746](https://github.com/Arize-ai/arize/commit/d7b774629cb2144688f489a224341bdf8714aba4))
* **datasets:** add batched `delete_examples` ([#77131](https://github.com/Arize-ai/arize/issues/77131)) ([a713b5a](https://github.com/Arize-ai/arize/commit/a713b5a0f0aa74da6c5752fda2053cf67b476bdf))
* **annotation-configs:** add update functionality ([#77822](https://github.com/Arize-ai/arize/issues/77822)) ([3d476a0](https://github.com/Arize-ai/arize/commit/3d476a0acdbe89fc1957f256b2f7f34fd12fc257))
* **annotation-configs:** splitting create function into functions per type ([#78082](https://github.com/Arize-ai/arize/issues/78082)) ([c7ec542](https://github.com/Arize-ai/arize/commit/c7ec542450d3c34a1a6724176e3705db4a7b1eee))

### 💫 Code Refactoring

* promote 5 endpoints from alpha to beta ([#77386](https://github.com/Arize-ai/arize/issues/77386)) ([64fd321](https://github.com/Arize-ai/arize/commit/64fd321a7be190ed1e91d4b0133122644e11d441))

### 🐛 Bug Fixes

* **experiments:** generate SDK experiment run IDs as UUIDv7 ([#77766](https://github.com/Arize-ai/arize/issues/77766)) ([8a7ab70](https://github.com/Arize-ai/arize/commit/8a7ab7052a19fc9dde49e25797426e15866cad3e))

## [8.38.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.37.1...arize-python-sdk/v8.38.0) (2026-07-02)


### 🎁 New Features

* **audit-logs:** GET /v2/audit-logs — paginated audit log retrieval for enterprise accounts ([#72292](https://github.com/Arize-ai/arize/issues/72292)) ([3a0a4d2](https://github.com/Arize-ai/arize/commit/3a0a4d28d8ee789ed72e1c6ce515c330d02782b1))
* **experiments:** Cursor pagination for GET /v2/experiments/{experiment_id}/runs ([#76009](https://github.com/Arize-ai/arize/issues/76009)) ([fdafcb4](https://github.com/Arize-ai/arize/commit/fdafcb462ea9e95f45838e6f411b7199e3804bd6)), closes [#71230](https://github.com/Arize-ai/arize/issues/71230)


### 🐛 Bug Fixes

* add harness/remote evaluator to rest api for GET  ([#77172](https://github.com/Arize-ai/arize/issues/77172)) ([743115c](https://github.com/Arize-ai/arize/commit/743115cc8c24227f6148371e34f4967ccafcb93c)), closes [#77058](https://github.com/Arize-ai/arize/issues/77058)


### 📚 Documentation

* update sphinx docs ([#76270](https://github.com/Arize-ai/arize/issues/76270)) ([7622621](https://github.com/Arize-ai/arize/commit/7622621334872fb9ef8e6914c75a8bdbbf4f4460))

## [8.37.1](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.37.0...arize-python-sdk/v8.37.1) (2026-06-25)


### 🐛 Bug Fixes

* **Spans** For delete, structured 200 with completed/deleted/not_deleted, 503 for errors ([#73611](https://github.com/Arize-ai/arize/issues/73611)) ([d9ceb12](https://github.com/Arize-ai/arize/commit/d9ceb122a2484302767bb1e86539be3abca8b0aa))
* **Config:** honour single_port for HTTP API and OTLP endpoints ([#75813](https://github.com/Arize-ai/arize/issues/75813)) ([7784eed](https://github.com/Arize-ai/arize/commit/7784eeda5b09829d73c49ae64af73b651c1ef81c))

## [8.37.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.36.0...arize-python-sdk/v8.37.0) (2026-06-23)


### 🎁 New Features

* **datasets:** add cursor pagination for List Dataset Examples ([#76007](https://github.com/Arize-ai/arize/issues/76007)) ([47a9d4a](https://github.com/Arize-ai/arize/commit/47a9d4ab3d17b8ccaf741cceb848ef0c8ba9dec4))

## [8.36.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.35.0...arize-python-sdk/v8.36.0) (2026-06-23)


### 🎁 New Features

* **annotations:** promote annotation /annotate endpoints to beta + cap queue annotate array ([#75836](https://github.com/Arize-ai/arize/issues/75836)) ([d1bf960](https://github.com/Arize-ai/arize/commit/d1bf960076ff425d4f4cfd979ba2fa2976ab75b1))


### 🐛 Bug Fixes

* gate nest_asyncio recommendation by python version ([#75530](https://github.com/Arize-ai/arize/issues/75530)) ([e1376b2](https://github.com/Arize-ai/arize/commit/e1376b203b66befaf0d4bb9df606cf1de7363ab8))
* **caching:** respect enable_caching when writing dataset to cache in list_examples ([#75812](https://github.com/Arize-ai/arize/issues/75812)) ([3ca7383](https://github.com/Arize-ai/arize/commit/3ca73831573473f5815f17f42a7914c37c553a6f)), closes [#75531](https://github.com/Arize-ai/arize/issues/75531)

## [8.35.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.34.0...arize-python-sdk/v8.35.0) (2026-06-11)


### 🎁 New Features

* **api-keys:** add revoke support ([#74112](https://github.com/Arize-ai/arize/issues/74112)) ([28198d3](https://github.com/Arize-ai/arize/commit/28198d3ee3e72502016af6b10b8ba2b98fcbbbd5))

### 💫 Code Refactoring

* **api-keys:** removed delete method ([#74112](https://github.com/Arize-ai/arize/issues/74112)) ([28198d3](https://github.com/Arize-ai/arize/commit/28198d3ee3e72502016af6b10b8ba2b98fcbbbd5))

## [8.34.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.33.0...arize-python-sdk/v8.34.0) (2026-06-10)


### 🎁 New Features

* **sdk-config:** add default_headers support ([#74380](https://github.com/Arize-ai/arize/issues/74380)) ([ce31931](https://github.com/Arize-ai/arize/commit/ce31931c4c3176a617083e75283375c45ba3cefe))


### 🐛 Bug Fixes

* **datasets:** reject binary columns at ingest (flightserver + Python SDK) ([#74312](https://github.com/Arize-ai/arize/issues/74312)) ([5a1467c](https://github.com/Arize-ai/arize/commit/5a1467c18ff17707b76e858925d90c16cc240d60))


### 💫 Code Refactoring

* **arrow-flight:** use SDKConfiguration as direct input of ArizeFlightClient ([#74380](https://github.com/Arize-ai/arize/issues/74380)) ([ce31931](https://github.com/Arize-ai/arize/commit/ce31931c4c3176a617083e75283375c45ba3cefe))

## [8.33.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.32.1...arize-python-sdk/v8.33.0) (2026-06-08)


### 🎁 New Features

* **experiments:** support for appending experiment runs ([#72134](https://github.com/Arize-ai/arize/issues/72134)) ([f761a25](https://github.com/Arize-ai/arize/commit/f761a259acb04dd40ea489f1e8e1f09143d01ecb))

## [8.32.1](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.32.0...arize-python-sdk/v8.32.1) (2026-06-05)


### 🐛 Bug Fixes

* add missing Bulk delete response object ([#74063](https://github.com/Arize-ai/arize/issues/74063)) ([22b2594](https://github.com/Arize-ai/arize/commit/22b2594938a6fdbead5e32416dd53717ac4d6b67))

## [8.32.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.31.0...arize-python-sdk/v8.32.0) (2026-06-02)


### 🎁 New Features

* **users:** give bulk-delete results separate UserID and Email fields ([#73532](https://github.com/Arize-ai/arize/issues/73532)) ([aeeaaf5](https://github.com/Arize-ai/arize/commit/aeeaaf55f21f81ab7fe01c4b40066f44606ace97))


### ❔ Miscellaneous Chores

* promote evaluators, role-bindings (CRUD), spans list, and users to BETA ([#73280](https://github.com/Arize-ai/arize/issues/73280)) ([ad1ee37](https://github.com/Arize-ai/arize/commit/ad1ee374872dd0d9afdbcccec1b74275b26d3a7c))


## [8.31.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.30.1...arize-python-sdk/v8.31.0) (2026-06-02)


### 🎁 New Features

* **prompts:** add get version support ([#73169](https://github.com/Arize-ai/arize/issues/73169)) ([ab4ad3a](https://github.com/Arize-ai/arize/commit/ab4ad3a4b18e0890e0135b15f4c4e89be4899046))


### 🐛 Bug Fixes

* set default pagination limit to 50 for all list operations ([#73195](https://github.com/Arize-ai/arize/issues/73195)) ([ac402f3](https://github.com/Arize-ai/arize/commit/ac402f37a099a09f0eee65952418509c89113ea2))


### 💫 Code Refactoring

* **prompts:** rename `prompts.get_label` to `prompts.get_version_by_label` ([#73168](https://github.com/Arize-ai/arize/issues/73168)) ([67094cb](https://github.com/Arize-ai/arize/commit/67094cb3b4bc8e632b30982b37e1c6fb3cb44429))
* **spans:** `spans.annotate_spans` to `spans.annotate` ([#73168](https://github.com/Arize-ai/arize/issues/73168)) ([67094cb](https://github.com/Arize-ai/arize/commit/67094cb3b4bc8e632b30982b37e1c6fb3cb44429))

## [8.30.1](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.30.0...arize-python-sdk/v8.30.1) (2026-05-30)


### ❔ Miscellaneous Chores

* promote annotation-queues, organizations, prompts, roles, spaces to BETA ([#72421](https://github.com/Arize-ai/arize/issues/72421)) ([745ee18](https://github.com/Arize-ai/arize/commit/745ee18a34b1b89f1b3a80d96a196c53ea838682))

## [8.30.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.29.1...arize-python-sdk/v8.30.0) (2026-05-28)


### 🎁 New Features

* **projects:** support for update project ([#72937](https://github.com/Arize-ai/arize/issues/72937)) ([270605f](https://github.com/Arize-ai/arize/commit/270605fadb630c306d4c73b2752c9f46663a23e3))

## [8.29.1](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.29.0...arize-python-sdk/v8.29.1) (2026-05-27)


### 🐛 Bug Fixes

* resolve type-check errors in users, api-keys, evaluators, annotation-configs, and tasks ([#72432](https://github.com/Arize-ai/arize/issues/72432)) ([ea899a1](https://github.com/Arize-ai/arize/commit/ea899a1ad478deafd9d3a14123ddd3cb90492860))

## [8.29.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.28.3...arize-python-sdk/v8.29.0) (2026-05-27)


### 🎁 New Features

* **experiments:** populate experiment span metadata with dataset and experiment keys ([#70739](https://github.com/Arize-ai/arize/issues/70739)) ([72dfabb](https://github.com/Arize-ai/arize/commit/72dfabb2b3626aff391f604f55d862a0301cef49))


### 🐛 Bug Fixes

* move PaginationMetadata and datetime out of TYPE_CHECKING in users/types.py ([#72683](https://github.com/Arize-ai/arize/issues/72683)) ([98286fb](https://github.com/Arize-ai/arize/commit/98286fb208c742ab5bd6e3528199c710498166c9))

## [8.28.3](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.28.2...arize-python-sdk/v8.28.3) (2026-05-21)


### 💫 Code Refactoring

* extract inline response schemas to named schemas ([#72523](https://github.com/Arize-ai/arize/issues/72523)) ([a1f4259](https://github.com/Arize-ai/arize/commit/a1f42591e0895b4d20ea3abc9f755ab0f89b4ec2))

## [8.28.2](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.28.1...arize-python-sdk/v8.28.2) (2026-05-21)


### 🐛 Bug Fixes

* **prompts:** add SDK wrapper types with clean __str__ for CLI display ([#72435](https://github.com/Arize-ai/arize/issues/72435)) ([0e6e454](https://github.com/Arize-ai/arize/commit/0e6e4543772e23cb19fdd4eb911cd571302b1259))
* raise AmbiguousNameError when multiple spaces share the same name ([#72449](https://github.com/Arize-ai/arize/issues/72449)) ([6e71959](https://github.com/Arize-ai/arize/commit/6e71959db6b952aad77648532921355c028cfb98))
* **users:** patch UsersList200Response.to_df to fix ax users list crash ([#72428](https://github.com/Arize-ai/arize/issues/72428)) ([9e31c1e](https://github.com/Arize-ai/arize/commit/9e31c1e44f0710560f308d7d53b06a74a7b15af0))

## [8.28.1](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.28.0...arize-python-sdk/v8.28.1) (2026-05-21)


### 🐛 Bug Fixes

* **prompts:** add missing fields breaking prompts.get() ([#72583](https://github.com/Arize-ai/arize/issues/72583)) ([6954a17](https://github.com/Arize-ai/arize/commit/6954a1775c3c1b409e6dca7399a29ca7cc3a1918)), closes [#72582](https://github.com/Arize-ai/arize/issues/72582)

## [8.28.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.27.0...arize-python-sdk/v8.28.0) (2026-05-20)


### 🎁 New Features

* **types:** extract inline enums for annotation_queues ([#71641](https://github.com/Arize-ai/arize/issues/71641)) ([0f89415](https://github.com/Arize-ai/arize/commit/0f8941500ff1b838e8b839124b5d61268aa9ece0))
* **types:** extract inline enums for api_keys ([#71644](https://github.com/Arize-ai/arize/issues/71644)) ([4f91923](https://github.com/Arize-ai/arize/commit/4f9192351487624fb0eca3bbf90d4463bccb3e5b))
* **types:** extract inline enums for evaluators ([#71639](https://github.com/Arize-ai/arize/issues/71639)) ([b83731e](https://github.com/Arize-ai/arize/commit/b83731eb098a71b1f29c1293b26ea4d5344e8916))
* **types:** extract inline enums for tasks ([#71640](https://github.com/Arize-ai/arize/issues/71640)) ([eb14662](https://github.com/Arize-ai/arize/commit/eb1466253ba6f3f41a6bf0294e1614e2551539b4))
* **datasets:** Add update-dataset support for renaming a dataset ([#72037](https://github.com/Arize-ai/arize/issues/72037)) ([25623b4](https://github.com/Arize-ai/arize/commit/25623b4ef59383c1cc68b24cd083ae6427f89945))


### 🐛 Bug Fixes

* **cleanup:** use base64 Relay global IDs in OpenAPI spec examples ([#71993](https://github.com/Arize-ai/arize/issues/71993)) ([5903e5b](https://github.com/Arize-ai/arize/commit/5903e5b6bea4b149906f1fc45eb7aa8993eac2c9)), closes [#71246](https://github.com/Arize-ai/arize/issues/71246)

## [8.27.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.26.0...arize-python-sdk/v8.27.0) (2026-05-15)


### 🎁 New Features

* **api-keys:** `ArizeClient.api_keys.create_service_key()` and full API keys docs ([#71842](https://github.com/Arize-ai/arize/issues/71842)) ([6090c4e](https://github.com/Arize-ai/arize/commit/6090c4efb9477118a7f7ba0ae5a7cb3222315114))
* **users:** `ArizeClient.users.bulk_delete()` bulk convenience method ([#71843](https://github.com/Arize-ai/arize/issues/71843)) ([e87668a](https://github.com/Arize-ai/arize/commit/e87668a2ca22f0829f3a297b96c2d83aaf8868e9))
* **users:** `ArizeClient.users.find(email=...)` for exact email lookup ([#71841](https://github.com/Arize-ai/arize/issues/71841)) ([d103eb7](https://github.com/Arize-ai/arize/commit/d103eb70144a3e69de86f01180b54a4459d65f62))


### 💫 Code Refactoring

* **openapi:** add OrganizationCreate and OrganizationUpdate component ([22821e1](https://github.com/Arize-ai/arize/commit/22821e1aca1c137d51bc64d0e867cd2892b44666))

## [8.26.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.25.0...arize-python-sdk/v8.26.0) (2026-05-14)


### 🎁 New Features

* **annoation_configs:** add inline enums ([#71638](https://github.com/Arize-ai/arize/issues/71638)) ([5a9afa9](https://github.com/Arize-ai/arize/commit/5a9afa998a622fa924a212aea3c6a83f3e0eee30))
* **spans:** add `SpansClient.annotate_spans()` and flatten span annotations in `to_df` ([#71630](https://github.com/Arize-ai/arize/issues/71630)) ([d993c52](https://github.com/Arize-ai/arize/commit/d993c5256f0ef47e6adeba492cc80c28bc337f55))
* **tasks:** expose `example_ids` and `evaluation_task_ids` in `trigger_run` ([#71601](https://github.com/Arize-ai/arize/issues/71601)) ([39da696](https://github.com/Arize-ai/arize/commit/39da696acfdfad917cb389c36cca11fbce55beee))


### 🐛 Bug Fixes

* send Content-Type: application/json on no-body POST requests ([#71822](https://github.com/Arize-ai/arize/issues/71822)) ([1f7aa93](https://github.com/Arize-ai/arize/commit/1f7aa937a738412b40540c3d42af85a9e85f8bd8))

## [8.25.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.24.0...arize-python-sdk/v8.25.0) (2026-05-13)


### 🎁 New Features

* Add structured annotations to dataset examples and experiment runs responses ([#69284](https://github.com/Arize-ai/arize/issues/69284)) ([c32872e](https://github.com/Arize-ai/arize/commit/c32872e8dbcf482300e417fd2f110153c6244349))
* Align dataset/experiment annotate endpoints to 202 empty body ([#70693](https://github.com/Arize-ai/arize/issues/70693)) ([7caad8e](https://github.com/Arize-ai/arize/commit/7caad8eba4dcf36f5c021ffd5f436cd13a9b4399))
* Delete spans ([#69052](https://github.com/Arize-ai/arize/issues/69052)) ([9a0ef3b](https://github.com/Arize-ai/arize/commit/9a0ef3b3296d96412b779418dfaa15f245b1dacf))


### 🐛 Bug Fixes

* **users:** add to_df patch and Pydantic domain types for user/org/space roles ([#71538](https://github.com/Arize-ai/arize/issues/71538)) ([80871a9](https://github.com/Arize-ai/arize/commit/80871a9f40a8165cd341f73fa8a9a5e9a3431688))


### 💫 Code Refactoring

* **sdk:** remove _from_generated helpers, use field_validator coercion ([#71620](https://github.com/Arize-ai/arize/issues/71620)) ([98c511f](https://github.com/Arize-ai/arize/commit/98c511f0988ac2808b7d175f1a47fef7796a3da6))

## [8.24.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.23.0...arize-python-sdk/v8.24.0) (2026-05-12)


### 🎁 New Features

* **users:** Add users management support ([#70277](https://github.com/Arize-ai/arize/issues/70277)) ([3de9171](https://github.com/Arize-ai/arize/commit/3de9171a0cb0d616d97c21f4eb0de24182226ff7))


### ❔ Miscellaneous Chores

* **deps-dev:** bump pytest from 8.4.2 to 9.0.3 in /sdk/python/arize/v8 ([#71509](https://github.com/Arize-ai/arize/issues/71509)) ([a82c1d5](https://github.com/Arize-ai/arize/commit/a82c1d5510850f53ff3d0111538688d5438b9c81))

## [8.23.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.22.4...arize-python-sdk/v8.23.0) (2026-05-11)


### 🎁 New Features

* **api-keys:** extend GET /v2/api-keys with space_id and user_id filters ([#70697](https://github.com/Arize-ai/arize/issues/70697)) ([06dfc73](https://github.com/Arize-ai/arize/commit/06dfc73f9f3d7eb08c9d3c9435ff17d3462fa5e3))
* add run_experiment task type ([#70545](https://github.com/Arize-ai/arize/issues/70545)) ([2ed75b9](https://github.com/Arize-ai/arize/commit/2ed75b998fb90298575329f4a63c95435a9a74b2))

## [8.22.4](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.22.3...arize-python-sdk/v8.22.4) (2026-05-08)


### ❔ Miscellaneous Chores

* add missing pre-defined metadata headers ([#70404](https://github.com/Arize-ai/arize/issues/70404)) ([b8ccabb](https://github.com/Arize-ai/arize/commit/b8ccabbcb3cb042d696b6009e170a74e3ad28a8d))


### 📚 Documentation

* limit docs switcher to minor releases, cap at 10 v8 + 1 v7 ([#70860](https://github.com/Arize-ai/arize/issues/70860)) ([16345e6](https://github.com/Arize-ai/arize/commit/16345e6f52d99aaf2c8cd279154f8ea5b9df87e7))

## [8.22.3](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.22.2...arize-python-sdk/v8.22.3) (2026-05-07)


### 🐛 Bug Fixes

* **sdk:** Respect `request_verify` for REST API commands ([#69838](https://github.com/Arize-ai/arize/issues/69838)) ([31b8f3c](https://github.com/Arize-ai/arize/commit/31b8f3c4915f5b5e6fb6cd5ba695501a0ff84e63))

## [8.22.2](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.22.1...arize-python-sdk/v8.22.2) (2026-05-07)


### 🐛 Bug Fixes

* **annotation-queues:** Update how "unset" behaviour works for annotation queues. ([#69699](https://github.com/Arize-ai/arize/issues/69699)) ([5c82539](https://github.com/Arize-ai/arize/commit/5c82539815c7f727fc6ee8b82a752fd2931ea5b9))
* eval columns dropped when provided in eval.&lt;name&gt;.&lt;field&gt; format (which is the same format AX generates for experiments) ([#70650](https://github.com/Arize-ai/arize/issues/70650)) ([c752a6f](https://github.com/Arize-ai/arize/commit/c752a6fdafcfdb3c1f21ddcaeaf493661ced12c5))
* **spans:** preserve user-defined attributes through log_spans round-trip ([#70464](https://github.com/Arize-ai/arize/issues/70464)) ([6ff0e2f](https://github.com/Arize-ai/arize/commit/6ff0e2f4cefc1470031cba7f6891c95c367616dd))

## [8.22.1](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.22.0...arize-python-sdk/v8.22.1) (2026-05-01)


### 🐛 Bug Fixes

* **arrow:** normalize legacy 'result' column to 'output' across schemas ([#70119](https://github.com/Arize-ai/arize/issues/70119)) ([05e0f49](https://github.com/Arize-ai/arize/commit/05e0f49b536f88303ca1264940cde7682d8e13b4))

## [8.22.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.21.0...arize-python-sdk/v8.22.0) (2026-04-29)


### 🎁 New Features

* extend evaluators API for code evaluator configs ([#69121](https://github.com/Arize-ai/arize/issues/69121)) ([1d136e4](https://github.com/Arize-ai/arize/commit/1d136e4d7eb009212dfb872d67725266d12d6c66))


### 🐛 Bug Fixes

* validate actuals for MULTI_CLASS in training/validation environments ([#69829](https://github.com/Arize-ai/arize/issues/69829)) ([b0a9455](https://github.com/Arize-ai/arize/commit/b0a9455f4a6774dce56a2e53d3f11d6f6c90a407))

## [8.21.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.20.0...arize-python-sdk/v8.21.0) (2026-04-29)


### 🎁 New Features

* **experiments:** add force_http fallback ([#69748](https://github.com/Arize-ai/arize/issues/69748)) ([9f15a55](https://github.com/Arize-ai/arize/commit/9f15a55821920bd5c7869f2db1cd6eb2e3444a56))

## [8.20.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.19.0...arize-python-sdk/v8.20.0) (2026-04-28)


### 🎁 New Features

* **types:** add missing public type re-exports to types.py files ([#69709](https://github.com/Arize-ai/arize/issues/69709)) ([59a8a90](https://github.com/Arize-ai/arize/commit/59a8a90f30698b29bb3fd40344ea7f6fa464e654))


### 🐛 Bug Fixes

* **experiments:** make ExperimentRun.output nullable, surface error field ([#67390](https://github.com/Arize-ai/arize/issues/67390)) ([#69695](https://github.com/Arize-ai/arize/issues/69695)) ([26ab10b](https://github.com/Arize-ai/arize/commit/26ab10b7bdfb57f2c18697675587e462ccbddfe6))

## [8.19.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.18.0...arize-python-sdk/v8.19.0) (2026-04-24)


### 🎁 New Features

* **organizations:** add organizations.delete ([#69535](https://github.com/Arize-ai/arize/issues/69535)) ([06677b5](https://github.com/Arize-ai/arize/commit/06677b538eaf6cf8f438873d12b3c84fd91a925c))


### 🐛 Bug Fixes

* **experiments:** split Flight connection lifecycle in experiments.run() ([#69489](https://github.com/Arize-ai/arize/issues/69489)) ([fae2302](https://github.com/Arize-ai/arize/commit/fae2302ce5250ba5289003de49dc50cc68794a1d))
* **rest_api:** proper schema for provider params ([#67787](https://github.com/Arize-ai/arize/issues/67787)) ([63108e4](https://github.com/Arize-ai/arize/commit/63108e4413681cfb702e51f2f6cdf65c52dbaa99))

## [8.18.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.17.0...arize-python-sdk/v8.18.0) (2026-04-23)


### 🎁 New Features

* **annotations:** add annotate_examples and annotate_runs methods ([#69280](https://github.com/Arize-ai/arize/issues/69280)) ([5909e21](https://github.com/Arize-ai/arize/commit/5909e218032252bf5b3a057a64ccc111d005e57d))
* **prompts:** prompts v2 API audit improvements ([#68525](https://github.com/Arize-ai/arize/issues/68525)) ([4583acc](https://github.com/Arize-ai/arize/commit/4583acc426e4e5d2491dc97117e13cb4d0050b36))
* **tasks:** add update() and delete() to Python SDK TasksClient ([#69115](https://github.com/Arize-ai/arize/issues/69115)) ([eec7a38](https://github.com/Arize-ai/arize/commit/eec7a38e011eed0a85cf2cd6c68908da3adc8570))

## [8.17.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.16.0...arize-python-sdk/v8.17.0) (2026-04-22)


### 🎁 New Features

* add DatasetWithExampleIds response for dataset examples endpoints ([#68638](https://github.com/Arize-ai/arize/issues/68638)) ([8fb25bc](https://github.com/Arize-ai/arize/commit/8fb25bc1d72453f3fa2b804c528d9a1b02500862))
* **types:** add and expose public type aliases for all SDK subdomains ([#69021](https://github.com/Arize-ai/arize/issues/69021), [#69143](https://github.com/Arize-ai/arize/issues/69143)) ([19344d2](https://github.com/Arize-ai/arize/commit/19344d2ec3c15cda8506810f1a854dccd6005d5e)), ([d8c7a27](https://github.com/Arize-ai/arize/commit/d8c7a2717eeafd19e7e5492faa7803392cb95e99))


## [8.16.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.15.0...arize-python-sdk/v8.16.0) (2026-04-17)


### 🎁 New Features

* add space name/ID resolution to api_keys.create() ([#68888](https://github.com/Arize-ai/arize/issues/68888)) ([59c9847](https://github.com/Arize-ai/arize/commit/59c984763ae891ef9e0db00401db3ebf16061949))

## [8.15.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.14.0...arize-python-sdk/v8.15.0) (2026-04-16)


### 🎁 New Features

* **organizations:** add OrganizationsClient with list/get/create/update support ([#68643](https://github.com/Arize-ai/arize/issues/68643)) ([212370c](https://github.com/Arize-ai/arize/commit/212370cbd9f3e9b981c8c05135eea9a0ac9582eb))


### 🐛 Bug Fixes

* **role-bindings:** propagate ConflictException instead of swallowing it ([#68766](https://github.com/Arize-ai/arize/issues/68766)) ([b23a5f9](https://github.com/Arize-ai/arize/commit/b23a5f957ca5cba59d7446ddd2d7d96a2900e886))

## [8.14.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.13.0...arize-python-sdk/v8.14.0) (2026-04-16)


### 🎁 New Features

* **roles:** support name or ID in RolesClient.update() ([#68641](https://github.com/Arize-ai/arize/issues/68641)) ([46a6f68](https://github.com/Arize-ai/arize/commit/46a6f68371b9b16db5c0433d819915d5f4317183))

## [8.13.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.12.0...arize-python-sdk/v8.13.0) (2026-04-15)


### 🎁 New Features

* **spaces:** add delete space support ([#68714](https://github.com/Arize-ai/arize/issues/68714)) ([9f09df0](https://github.com/Arize-ai/arize/commit/9f09df05753178b93acf91eedc065223733a2cb7))

## [8.12.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.11.0...arize-python-sdk/v8.12.0) (2026-04-14)


### 🎁 New Features

* **resource-restrictions-and-role-bindings:** add ResourceRestrictionsClient and RoleBindingsClient subclients ([#67232](https://github.com/Arize-ai/arize/issues/67232)) ([437617f](https://github.com/Arize-ai/arize/commit/437617f6bb082bf27ff5f0ad1260ea5a84a4c41b))


### ❔ Miscellaneous Chores

* add pre-commit hooks for Python v8 SDK, arize-ax-cli, and JS ax-client ([#67671](https://github.com/Arize-ai/arize/issues/67671)) ([8ac0c83](https://github.com/Arize-ai/arize/commit/8ac0c835441ae65bdcc7ec84161f7f76174f7a44))

## [8.11.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.10.0...arize-python-sdk/v8.11.0) (2026-04-02)


### 🎁 New Features

* Add annotation queue module ([#66427](https://github.com/Arize-ai/arize/issues/66427)) ([b7e6686](https://github.com/Arize-ai/arize/commit/b7e668642bc2bf42e8a604115795326c8da5e1ad))
* add max_past_years config  ([#67713](https://github.com/Arize-ai/arize/issues/67713)) ([a565ad0](https://github.com/Arize-ai/arize/commit/a565ad0113d56345a6ae8a486862b2e8cbbd1095))
* support custom max past years for timestamp validation ([#67484](https://github.com/Arize-ai/arize/issues/67484)) ([c278a77](https://github.com/Arize-ai/arize/commit/c278a7734905ae51caed33b4435fdf5b92952966))


## [8.10.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.9.2...arize-python-sdk/v8.10.0) (2026-04-01)


### 🎁 New Features

* **roles:** support name_or_id in RolesClient.get() and .delete() ([#67391](https://github.com/Arize-ai/arize/issues/67391)) ([c9a89f1](https://github.com/Arize-ai/arize/commit/c9a89f15eeb863ac753356dbda3e5de8a6ea2af8))

## [8.9.2](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.9.1...arize-python-sdk/v8.9.2) (2026-03-30)


### 🐛 Bug Fixes

* **data:** exclude list and ndarray from missing-value detection in is_missing_value ([#67324](https://github.com/Arize-ai/arize/issues/67324)) ([3041036](https://github.com/Arize-ai/arize/commit/30410361d88402cf6e5b08662deed43ffd162450))

## [8.9.1](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.9.0...arize-python-sdk/v8.9.1) (2026-03-30)


### 🐛 Bug Fixes

* consistent name/ID resolution for tasks.list and spans.list ([#67231](https://github.com/Arize-ai/arize/issues/67231)) ([d70aa4c](https://github.com/Arize-ai/arize/commit/d70aa4c4e533d133cf3c69818e98ff57f1d73a23))

## [8.9.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.8.1...arize-python-sdk/v8.9.0) (2026-03-28)


### 🎁 New Features

* enable using names and IDs for resource location ([#66416](https://github.com/Arize-ai/arize/issues/66416)) ([fff3bf0](https://github.com/Arize-ai/arize/commit/fff3bf0bc317bab4f56ee00415f68a3df957c9f5))
* add RolesClient ([#66239](https://github.com/Arize-ai/arize/issues/66239)) ([e69b1e1](https://github.com/Arize-ai/arize/commit/e69b1e16764809f7624f8ac4fc07d491a1d78c77)), closes [#66232](https://github.com/Arize-ai/arize/issues/66232)

### 💫 Code Refactoring

* replace Permission enum with auto-generated one ([#66564](https://github.com/Arize-ai/arize/issues/66564)) ([1b3b3b6](https://github.com/Arize-ai/arize/commit/1b3b3b62933fc1c79266c6f1d2fcac05d0d8451d))


### ❔ Miscellaneous Chores

* Add upgrade suggestion to SDK pre-release warnings ([#66879](https://github.com/Arize-ai/arize/issues/66879)) ([8c47f31](https://github.com/Arize-ai/arize/commit/8c47f31f1cac29121da13c9a9161a8493af4070d))

## [8.8.1](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.8.0...arize-python-sdk/v8.8.1) (2026-03-23)


### 🐛 Bug Fixes

* annotation-configs create always created freeform configs ([#66405](https://github.com/Arize-ai/arize/issues/66405)) ([46dbf42](https://github.com/Arize-ai/arize/commit/46dbf4226366366e32211e711d89ecc427a1d0e3))

## [8.8.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.7.0...arize-python-sdk/v8.8.0) (2026-03-21)


### 🎁 New Features

* **tasks:** Implement tasks and task runs client ([#66089](https://github.com/Arize-ai/arize/issues/66089)) ([1faca44](https://github.com/Arize-ai/arize/commit/1faca441e9257d9d46ad61a9706c3d7a4e8c93b8))


### 🐛 Bug Fixes

* extend to_df support to additional List200Response models ([#66354](https://github.com/Arize-ai/arize/issues/66354)) ([50252d6](https://github.com/Arize-ai/arize/commit/50252d6264338af364088cf725b8b2473ef1646b))


### 💫 Code Refactoring

* **api-keys:** centralize ApiKeyStatus schema and update references ([#66333](https://github.com/Arize-ai/arize/issues/66333)) ([e32438d](https://github.com/Arize-ai/arize/commit/e32438d56098a25bd925c17ee262e0895e9f5ab6))

## [8.7.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.6.0...arize-python-sdk/v8.7.0) (2026-03-19)


### 🎁 New Features

* Add evaluators subclient ([#65528](https://github.com/Arize-ai/arize/issues/65528)) ([66b9113](https://github.com/Arize-ai/arize/commit/66b91135eb6cf76c840b2afe2362955b77c19d66))

## [8.6.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.5.0...arize-python-sdk/v8.6.0) (2026-03-17)


### 🎁 New Features

* **prompts:** add PromptsClient for /v2/prompts endpoints ([#65174](https://github.com/Arize-ai/arize/issues/65174)) ([b709bbe](https://github.com/Arize-ai/arize/commit/b709bbe148a70816e7d4b67573e80b21caf709e8))
* **py-sdk:** add AiIntegrationsClient for /v2/ai-integrations ([#65051](https://github.com/Arize-ai/arize/issues/65051)) ([83c27cf](https://github.com/Arize-ai/arize/commit/83c27cfb9d4f2000ac32af66c4c227bab9383c03))
* **python-sdk:** API Keys Create/List/Delete ([#64923](https://github.com/Arize-ai/arize/issues/64923)) ([818badd](https://github.com/Arize-ai/arize/commit/818badd86f76577e9a600d1a71624e8bec25ed68))
* **spaces:** Spaces CLI CRUD ([#64776](https://github.com/Arize-ai/arize/issues/64776)) ([54e3edf](https://github.com/Arize-ai/arize/commit/54e3edf42b6c2fbb438fba3dab7d7ec62c0b9f40))


### 🐛 Bug Fixes

* **sdk:** Exit early on authentication errors ([#65266](https://github.com/Arize-ai/arize/issues/65266)) ([55e4dee](https://github.com/Arize-ai/arize/commit/55e4dee7a7c8b15d75be6a72c091f062dd2811ab))
* **api-keys:** rename regenerate endpoint to refresh ([#65562](https://github.com/Arize-ai/arize/issues/65562)) ([36df84f](https://github.com/Arize-ai/arize/commit/36df84ff50fc77d121173cb449b49344e9b9dded))


### ❔ Miscellaneous Chores

* Add AGENTS.md for SDKs and CLI ([#65353](https://github.com/Arize-ai/arize/issues/65353)) ([ab80512](https://github.com/Arize-ai/arize/commit/ab80512f26e3b2d08cca6fcc9c831f1b633e55d3))


### 🧪 Tests

* **spans:** remove deprecated export_to_df warning tests ([#65402](https://github.com/Arize-ai/arize/issues/65402)) ([1278a31](https://github.com/Arize-ai/arize/commit/1278a31faa6552f71d82aa8bca2f3f15dc125877))

## [8.5.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.4.0...arize-python-sdk/v8.5.0) (2026-03-04)


### 🎁 New Features

* **py-sdk:** Add spaces client for list, get, update, create ([#63829](https://github.com/Arize-ai/arize/issues/63829)) ([8ba56bc](https://github.com/Arize-ai/arize/commit/8ba56bcb552104b769bb73848c3f0516eacb5571))

## [8.4.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.3.0...arize-python-sdk/v8.4.0) (2026-02-20)


### 🎁 New Features

* Annotation configs ([#63369](https://github.com/Arize-ai/arize/issues/63369)) ([d6a6b00](https://github.com/Arize-ai/arize/commit/d6a6b0011dcaafd1eeaf58551b264738c95170f3))

## [8.3.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.2.1...arize-python-sdk/v8.3.0) (2026-02-18)


### 🎁 New Features

* **deprecation:** add deprecation utilities and warnings to Arize SDK ([#62599](https://github.com/Arize-ai/arize/issues/62599)) ([7784067](https://github.com/Arize-ai/arize/commit/7784067ce4c583f5e2207278a0438306d34aece9))
* **spans:** add prerelease `list` endpoint with generated API client support ([#63340](https://github.com/Arize-ai/arize/issues/63340)) ([15319d0](https://github.com/Arize-ai/arize/commit/15319d099bc54e14639d889611b430cbfdf92174))

## [8.2.1](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.2.0...arize-python-sdk/v8.2.1) (2026-02-13)


### 🐛 Bug Fixes

* dict-to-model conversions using from_dict and remove redundant id indexing ([#62818](https://github.com/Arize-ai/arize/issues/62818)) ([14779c0](https://github.com/Arize-ai/arize/commit/14779c0ed91336715e01c72ac9900582de22c433))

## [8.2.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.1.0...arize-python-sdk/v8.2.0) (2026-02-11)


### 🎁 New Features

* Support text annotations when updating annotations ([#62764](https://github.com/Arize-ai/arize/issues/62764)) ([545eb42](https://github.com/Arize-ai/arize/commit/545eb42662ad852cef2a83256849cf98cd3d1588))

## [8.1.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.0.2...arize-python-sdk/v8.1.0) (2026-02-09)


### 🎁 New Features

* **responses:** support one-level expansion in `to_df` methods ([#62391](https://github.com/Arize-ai/arize/issues/62391)) ([899edeb](https://github.com/Arize-ai/arize/commit/899edeba53d7c1212127f0673af7c77af0820a87))
* **regions:** add `Region.list_regions` class method

### 🐛 Bug Fixes

* **config:** add max_val constraint to stream_max_workers

## [8.0.2](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.0.1...arize-python-sdk/v8.0.2) (2026-02-04)


### 📚 Documentation

* add optional extras to RTD build and local install ([#62097](https://github.com/Arize-ai/arize/issues/62097)) ([2549d6c](https://github.com/Arize-ai/arize/commit/2549d6c889857cf5dc4364034b283c5cd42280cf))

## [8.0.1](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v8.0.0...arize-python-sdk/v8.0.1) (2026-02-04)


### ❔ Miscellaneous Chores

* **docs:** add Read the Docs configuration file ([#62085](https://github.com/Arize-ai/arize/issues/62085)) ([2d06ef4](https://github.com/Arize-ai/arize/commit/2d06ef4ae8e5f569a69ff3ae45f2a2d95116de9a))

## [8.0.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.52.0...arize-python-sdk/v8.0.0) (2026-02-04)

 ### ⚠️ BREAKING CHANGES

 **Version 8 is a complete architectural redesign.** This is not an incremental update—the SDK has been rebuilt almost from the ground up.

 **📚 [Complete Migration Guide](https://arize.com/docs/api-clients/python/version-8/migration/index)**


## [7.52.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.51.2...arize-python-sdk/v7.52.0) (2026-01-21)


### 🎁 New Features

* add configurable timeout parameter for experiment task execution ([#59917](https://github.com/Arize-ai/arize/issues/59917)) ([b2ebb81](https://github.com/Arize-ai/arize/commit/b2ebb81b9e87779ed66a4333f1c189b2e3295e91))

## [7.51.2](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.51.1...arize-python-sdk/v7.51.2) (2025-12-02)


### ❔ Miscellaneous Chores

* increase multi class class limit to 500 ([#57731](https://github.com/Arize-ai/arize/issues/57731)) ([27c84c2](https://github.com/Arize-ai/arize/commit/27c84c2b732ed36cffb52d1602c1477d3665c2c8))

## [7.51.1](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.51.0...arize-python-sdk/v7.51.1) (2025-10-22)


### ❔ Miscellaneous Chores

* bump protobuf dependency upper bound to &lt;7 ([#55320](https://github.com/Arize-ai/arize/issues/55320)) ([68689da](https://github.com/Arize-ai/arize/commit/68689dab0a1c451ac9a94e0d690ca5eacaee6cbc))

## [7.51.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.50.0...arize-python-sdk/v7.51.0) (2025-09-18)


### 🎁 New Features

* add should_parallelize_exports as flag for sdk ([#52940](https://github.com/Arize-ai/arize/issues/52940)) ([45321dd](https://github.com/Arize-ai/arize/commit/45321ddd530d6571bad24b52060137b5030bb28d))


## [7.50.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.49.3...arize-python-sdk/v7.50.0) (2025-09-05)


### 🎁 New Features

* add max_chunksize as configurable parameter to create_dataset method ([#52500](https://github.com/Arize-ai/arize/issues/52500)) ([3dc616a](https://github.com/Arize-ai/arize/commit/3dc616a2dbe59baee6cb8aaf714adad2813fe43c))

## [7.49.3](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.49.2...arize-python-sdk/v7.49.3) (2025-08-27)


### ❔ Miscellaneous Chores 

* update gql dependency for prompthub client ([#51924](https://github.com/Arize-ai/arize/issues/51924)) ([cafcbdd](https://github.com/Arize-ai/arize/commit/cafcbdd9daa78edd36b0f84310946dbc3d6cb401))

## [7.49.2](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.49.1...arize-python-sdk/v7.49.2) (2025-08-26)


### 🐛 Bug Fixes

* pull prompts method pagination ([#51873](https://github.com/Arize-ai/arize/issues/51873)) ([3429bb1](https://github.com/Arize-ai/arize/commit/3429bb1ec4b9dacdf4c7d62326ec4b86717a4952))

## [7.49.1](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.49.0...arize-python-sdk/v7.49.1) (2025-08-20)


### 🐛 Bug Fixes

* Use milliseconds for annotations updated_at timestamps ([#51504](https://github.com/Arize-ai/arize/issues/51504)) ([4a6c968](https://github.com/Arize-ai/arize/commit/4a6c9687c521aa5428350b66f953c3c39412de4b))

## [7.49.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.48.3...arize-python-sdk/v7.49.0) (2025-08-19)


### 🎁 New Features

* add keys and host warnings  ([#50882](https://github.com/Arize-ai/arize/issues/50882)) ([fd2dabf](https://github.com/Arize-ai/arize/commit/fd2dabf667b5ff490615a567c4794036461443f6))
* use experiment id for experiment trace metadata ([#51089](https://github.com/Arize-ai/arize/issues/51089)) ([b7fb176](https://github.com/Arize-ai/arize/commit/b7fb176b416d452c1b6a75b29b5c6bfcadcc8aad))


### 🐛 Bug Fixes

* internal `_log_arrow_flight` calculation of records updated for different response types ([#51388](https://github.com/Arize-ai/arize/issues/51388)) ([ccf932e](https://github.com/Arize-ai/arize/commit/ccf932e841fa6e2f9dddd6de94b6ee5d1c37ad2a))

## [7.48.3](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.48.2...arize-python-sdk/v7.48.3) (2025-08-05)


### 🐛 Bug Fixes

* Add insecure argument for ArizeDatasetsClient ([#50637](https://github.com/Arize-ai/arize/issues/50637)) ([360cf94](https://github.com/Arize-ai/arize/commit/360cf94fed584a8be3e91396aee19134d973c7da))
* update log_evaluations_sync logging message  ([#50384](https://github.com/Arize-ai/arize/issues/50384)) ([357f784](https://github.com/Arize-ai/arize/commit/357f7843f9c5857645abd4c04e333fcdc2c94b45))

## [7.48.2](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.48.1...arize-python-sdk/v7.48.2) (2025-07-30)


### 🐛 Bug Fixes

* add validation for empty dataset for ArizeDatasetsClient ([#50260](https://github.com/Arize-ai/arize/issues/50260)) ([bdf728f](https://github.com/Arize-ai/arize/commit/bdf728f9b4f4d7eed5c3e93d36511d7223317e71))
* **datasets:** properly handles datatime/timestamp columns ([#49371](https://github.com/Arize-ai/arize/issues/49371)) ([8b65b70](https://github.com/Arize-ai/arize/commit/8b65b7099be41e3fd8bc555ad62565e2ade9df4f))

## [7.48.1](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.48.0...arize-python-sdk/v7.48.1) (2025-07-15)


### 🐛 Bug Fixes

* Formatting prompt templates to allow for mustache variables with string delimiters ([#49338](https://github.com/Arize-ai/arize/issues/49338)) ([69ceca3](https://github.com/Arize-ai/arize/commit/69ceca3749d66a761a6138370ce1e3ac243bf8bb))

## [7.48.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.47.0...arize-python-sdk/v7.48.0) (2025-07-14)


### 🎁 New Features

* **exporter**: enable pagination for export jobs ([#49190](https://github.com/Arize-ai/arize/issues/49190)) ([236a3a9](https://github.com/Arize-ai/arize/commit/236a3a9613472e9d819380e4ec50fc386f9f5963))

## [7.47.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.46.0...arize-python-sdk/v7.47.0) (2025-07-08)


### 🎁 New Features

* prompt hub SDK support pull by versionID and pull by prompt version label. ([#48354](https://github.com/Arize-ai/arize/issues/48354)) ([c8b361e](https://github.com/Arize-ai/arize/commit/c8b361e306f2103fc120524f325b79cda871e242))
* support tool calls in prompt hub SDK ([#48785](https://github.com/Arize-ai/arize/issues/48785)) ([28ec8aa](https://github.com/Arize-ai/arize/commit/28ec8aa0ab0d473f274fc2ca21c32e2171845cfc))


### 🐛 Bug Fixes

* Experiments logger fix ([#48940](https://github.com/Arize-ai/arize/issues/48940)) ([f308be8](https://github.com/Arize-ai/arize/commit/f308be80be93b7064ffcde894bfdff476b4bd585))
* promp_pull revert name back to prompt_name ([#48998](https://github.com/Arize-ai/arize/issues/48998)) ([21bbb0f](https://github.com/Arize-ai/arize/commit/21bbb0f716e46b981b9eea627fa6bbd6e1f9274f))

## [7.46.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.45.0...arize-python-sdk/v7.46.0) (2025-07-02)


### 🎁 New Features

* Support Sending in Additional Columns for Experiments  ([#48283](https://github.com/Arize-ai/arize/issues/48283)) ([e6c1e00](https://github.com/Arize-ai/arize/commit/e6c1e00c6196776ca36dd9f1817eb5ba7b2514c1))


### 🐛 Bug Fixes

* Allow falsy experiment outputs without raising exception ([#48594](https://github.com/Arize-ai/arize/issues/48594)) ([6ee6478](https://github.com/Arize-ai/arize/commit/6ee647845b95da2b0be685a810cf25ef7f11d1e5))

## [7.45.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.44.0...arize-python-sdk/v7.45.0) (2025-06-16)


### 🎁 New Features

* Add `scheme` argument to pandas client ([#47922](https://github.com/Arize-ai/arize/issues/47922)) ([70d20e7](https://github.com/Arize-ai/arize/commit/70d20e73ad871f27c5327f21d2a7a151434384bb))

## [7.44.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.43.1...arize-python-sdk/v7.44.0) (2025-06-12)


### 🎁 New Features

* Update evals logging to allow `session_eval.` and `trace_eval.` prefixes in addition to `eval.` ([#47592](https://github.com/Arize-ai/arize/issues/47592)) ([2184409](https://github.com/Arize-ai/arize/commit/21844096b78b6933c90fcac458295149bec8c6ba))

## [7.43.1](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.43.0...arize-python-sdk/v7.43.1) (2025-05-30)


### 🐛 Bug Fixes

* delete_experiment dependency sync ([#46796](https://github.com/Arize-ai/arize/issues/46796)) ([1373405](https://github.com/Arize-ai/arize/commit/13734056a6a2330c1ae9c33ca5002038444fc45b))

## [7.43.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.42.0...arize-python-sdk/v7.43.0) (2025-05-23)


### 🎁 New Features

* **experiments:** Add delete experiment method to ArizeDatasetsClient ([#46490](https://github.com/Arize-ai/arize/issues/46490)) ([74baf1b](https://github.com/Arize-ai/arize/commit/74baf1ba70f1620c48a1040bd7d0d117b14fcdea))


### 🐛 Bug Fixes

* Add toolchoice options for pull_prompts method in PromptHub API ([#46619](https://github.com/Arize-ai/arize/issues/46619)) ([5e171e4](https://github.com/Arize-ai/arize/commit/5e171e435cde3570a25692736c1a5edf76a054fc))

## [7.42.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.41.1...arize-python-sdk/v7.42.0) (2025-05-20)


### 🎁 New Features

* add log_metadata method for LLM span metadata updates ([#45860](https://github.com/Arize-ai/arize/issues/45860)) ([0fc2615](https://github.com/Arize-ai/arize/commit/0fc2615bb95688cb335a61806c018080aa450e44))


### 🐛 Bug Fixes

* use nanoseconds for annotations updated_at timestamp ([#46289](https://github.com/Arize-ai/arize/issues/46289)) ([6cbb486](https://github.com/Arize-ai/arize/commit/6cbb486479013dd7488b285f9e50fa21114fa57e))

## [7.41.1](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.41.0...arize-python-sdk/v7.41.1) (2025-05-15)


### 📚 Documentation

* New README landing page for `arize` package ([#45993](https://github.com/Arize-ai/arize/issues/45993)) ([b20ea1a](https://github.com/Arize-ai/arize/commit/b20ea1ab3ff8186457e10eef3b5d0bc893c020f5))

## [7.41.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.40.1...arize-python-sdk/v7.41.0) (2025-05-13)


### 🎁 New Features

* Update prompt hub client to use unified params for push prompt ([#45420](https://github.com/Arize-ai/arize/issues/45420)) ([17203b4](https://github.com/Arize-ai/arize/commit/17203b479a20b9f5ac47bd2ae6aa842b730b23f1))

### 🐛 Bug Fixes

* Log annotations validation and tests ([#45243](https://github.com/Arize-ai/arize/issues/45243)) ([8ce405f](https://github.com/Arize-ai/arize/commit/8ce405f0cde5c721f636b052c1a8c91e3b8adab0))
* Update whylabs integration client to upload dataframes in chunks ([#45846](https://github.com/Arize-ai/arize/issues/45846)) ([21ac184](https://github.com/Arize-ai/arize/commit/21ac1842e1458007b5ac81e259fd5aac41e24b5d))


## [7.40.1](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.40.0...arize-python-sdk/v7.40.1) (2025-04-29)


### 💫 Code Refactoring

* **pandas logger Client, ArizePromptClient(experimental):** deprecate developer_key in favor of api_key in pandas logger Client and ArizePromptClient constructors ([#45037](https://github.com/Arize-ai/arize/issues/45037)) ([0ada819](https://github.com/Arize-ai/arize/commit/0ada819d11648768b5551a89ba3fca7667f5484b))

## [7.40.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.39.0...arize-python-sdk/v7.40.0) (2025-04-24)


### 🎁 New Features

* **experimental, datasets:** deprecate developer_key parameter in ArizeDatasetsClient ([#44926](https://github.com/Arize-ai/arize/issues/44926)) ([dc928a1](https://github.com/Arize-ai/arize/commit/dc928a1c210a097fd1f347859ab914004d157b47))

## [7.39.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.38.1...arize-python-sdk/v7.39.0) (2025-04-24)


### 🎁 New Features

* log_annotations ([#44813](https://github.com/Arize-ai/arize/issues/44813)) ([5f83671](https://github.com/Arize-ai/arize/commit/5f83671ca3e36a779d656936a2a66dee196ad6a0))

## [7.38.1](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.38.0...arize-python-sdk/v7.38.1) (2025-04-14)


### 🐛 Bug Fixes

* Add and mark underscored headers for deprecation ([#44330](https://github.com/Arize-ai/arize/issues/44330)) ([ecb2a55](https://github.com/Arize-ai/arize/commit/ecb2a5582ae49f6138f0ed270f95d17904e39b86))

## [7.38.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.37.0...arize-python-sdk/v7.38.0) (2025-04-07)


### 🎁 New Features

* **CV:** Image segmentation support ([#43700](https://github.com/Arize-ai/arize/issues/43700)) ([413d531](https://github.com/Arize-ai/arize/commit/413d53164d444cd0fe04ac71fbd0d0fe736c5dea))

## [7.37.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.36.1...arize-python-sdk/v7.37.0) (2025-04-05)


### 🎁 New Features

* **experimental, prompt-hub:** Prompt Hub Client ([#42802](https://github.com/Arize-ai/arize/issues/42802)) ([f59d9b6](https://github.com/Arize-ai/arize/commit/f59d9b6c0c8f15425ee88837244249643d38bc3d))

## [7.36.1](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.36.0...arize-python-sdk/v7.36.1) (2025-04-04)


### 🐛 Bug Fixes

* **experimental, whylabs-vanguard:** add log_dataset_profile env parameter ([#43902](https://github.com/Arize-ai/arize/issues/43902)) ([31b6843](https://github.com/Arize-ai/arize/commit/31b68433aff483b1568d4faeb73ccf8e2129bc45))

## [7.36.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.35.4...arize-python-sdk/v7.36.0) (2025-03-06)


### 🎁 New Features

* **experimental, online_tasks:** Add `extract_nested_data_to_column` for preprocessing ([#42711](https://github.com/Arize-ai/arize/issues/42711)) ([58cb2d9](https://github.com/Arize-ai/arize/commit/58cb2d963e80ecb1c7bc7c2aece4d311284ae035))


### 🐛 Bug Fixes

* **experimental, whylabs-vanguard:** update client to recent version, require graphql_uri ([#42695](https://github.com/Arize-ai/arize/issues/42695)) ([526de3b](https://github.com/Arize-ai/arize/commit/526de3bf15c9540020b562a30ea039dd87eefa93))

## [7.35.4](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.35.3...arize-python-sdk/v7.35.4) (2025-03-04)


### 🐛 Bug Fixes

* **experimental, whylabs:** profile view support ([#42462](https://github.com/Arize-ai/arize/issues/42462)) ([eb2f0c0](https://github.com/Arize-ai/arize/commit/eb2f0c0374de7e1b1fb19097a05911c976137b75))

## [7.35.3](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.35.2...arize-python-sdk/v7.35.3) (2025-03-01)


### 🐛 Bug Fixes

* **experimental, whylabs-vanguard:** add graphql endpoint parameter, default model env for governance ([#42366](https://github.com/Arize-ai/arize/issues/42366)) ([3c32b91](https://github.com/Arize-ai/arize/commit/3c32b91852bced45729c213e11a11711ca74fabb))

## [7.35.2](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.35.1...arize-python-sdk/v7.35.2) (2025-02-27)


### 🐛 Bug Fixes

* **experimental, whylabs:** fix timestamp logic ([#42170](https://github.com/Arize-ai/arize/issues/42170)) ([cc97a37](https://github.com/Arize-ai/arize/commit/cc97a375313154286db67e1ca3625471c78b3e91))

## [7.35.1](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.35.0...arize-python-sdk/v7.35.1) (2025-02-21)


### 🐛 Bug Fixes

* **experimental, whylabs-vanguard:** fix profile adapter (generator) name ([#41953](https://github.com/Arize-ai/arize/issues/41953)) ([eff847f](https://github.com/Arize-ai/arize/commit/eff847f6d8cc672202b13a05a3b5d254ce718b0b))

## [7.35.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.34.0...arize-python-sdk/v7.35.0) (2025-02-20)


### 🎁 New Features

* **experimental, whylabs, whylabs-vanguard:** add vanguard governance and ingestion clients, add dataset tags, fix placeholder values  ([#41810](https://github.com/Arize-ai/arize/issues/41810)) ([e1c4933](https://github.com/Arize-ai/arize/commit/e1c4933271abd6c4ae3ecf046a3fa524fc9bdfef))


### 🐛 Bug Fixes

* **experimental, whylabs:** fix row count logic ([#41797](https://github.com/Arize-ai/arize/issues/41797)) ([ac00f7c](https://github.com/Arize-ai/arize/commit/ac00f7c523c74d290e95a83cc1d055d57193288d))

## [7.34.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.33.2...arize-python-sdk/v7.34.0) (2025-02-11)


### 🎁 New Features

* **experimental, whylabs:** integration client implementing log_profile, log_dataset ([#41287](https://github.com/Arize-ai/arize/issues/41287)) ([7ba655f](https://github.com/Arize-ai/arize/commit/7ba655f4c09b3c2d724ce4734e4d7f2f7edced04))


### 🧪 Tests

* **casting:** fix test_casting_config assertion checks ([#41481](https://github.com/Arize-ai/arize/issues/41481)) ([841cb72](https://github.com/Arize-ai/arize/commit/841cb7203c616d9f665ae8ccf8968867c2910b1b))

## [7.33.2](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.33.1...arize-python-sdk/v7.33.2) (2025-02-05)


### 🐛 Bug Fixes

* **experimental, whylabs:** Rename adapter class ([#41259](https://github.com/Arize-ai/arize/issues/41259)) ([8fbf179](https://github.com/Arize-ai/arize/commit/8fbf179e670d3d386d6a7b96b08074b32071181c))

## [7.33.1](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.33.0...arize-python-sdk/v7.33.1) (2025-02-03)


### 🐛 Bug Fixes 

* **(experimental, whylabs)** Remove implementation of Synth Data Generation from profiles ([#41123](https://github.com/Arize-ai/arize/issues/41123)) ([ea083e1](https://github.com/Arize-ai/arize/commit/ea083e11fa653d9a64bb28ebd7d9c203cb2ed606))

## [7.33.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.32.0...arize-python-sdk/v7.33.0) (2025-01-30)


### 🎁 New Features

* **(experimental)**: synthetic data generator for whylabs integration ([#41002](https://github.com/Arize-ai/arize/issues/41002)) ([e03c084](https://github.com/Arize-ai/arize/commit/e03c084439f708492002ba357c23080acbc4716e))


### 📚 Documentation

* rename datasets to datasets and experiments ([#41034](https://github.com/Arize-ai/arize/issues/41034)) ([ed4c6e7](https://github.com/Arize-ai/arize/commit/ed4c6e739813f08b6b8b1ba2004aa805ca2f8cd0))

## [7.32.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.31.1...arize-python-sdk/v7.32.0) (2025-01-23)


### 🎁 New Features

* support filtering columns on export ([#40618](https://github.com/Arize-ai/arize/pull/40618)) ([ce452b3](https://github.com/Arize-ai/arize/commit/ce452b3b1c89f88056654f0d5314503e50dd9230))


### 🐛 Bug Fixes

* boolean type column in dataframe not showing up in Arize platform after ingested as a dataset ([#40700](https://github.com/Arize-ai/arize/issues/40700)) ([f3b9784](https://github.com/Arize-ai/arize/commit/f3b9784e11e88e674e36f16378806601c495b43b)), closes [#40609](https://github.com/Arize-ai/arize/issues/40609)

## [7.31.1](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.31.0...arize-python-sdk/v7.31.1) (2025-01-08)


### 🐛 Bug Fixes

* strip scheme from host in exporter client argument ([#39916](https://github.com/Arize-ai/arize/issues/39916)) ([c439b1d](https://github.com/Arize-ai/arize/commit/c439b1d2c978685c4ed64da370ec1927087af2f2))

## [7.31.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.30.0...arize-python-sdk/v7.31.0) (2025-01-07)


### 🎁 New Features

* Add `DatasetSchema` proto object ([#39728](https://github.com/Arize-ai/arize/issues/39728)) ([a68c71e](https://github.com/Arize-ai/arize/commit/a68c71e4c94ca69e050cc14a9eb73caa0355b8fc))


### 🐛 Bug Fixes

* Use the correct type for open inference attributes.llm.tools column  ([#39742](https://github.com/Arize-ai/arize/issues/39742)) ([9345362](https://github.com/Arize-ai/arize/commit/9345362b8ecf8e1832e7dcfce4b01b9d9a84fb75))

## [7.30.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.29.4...arize-python-sdk/v7.30.0) (2024-12-17)


### 🎁 New Features

* Add support for Open Inference llm.tools attribute ([#39077](https://github.com/Arize-ai/arize/issues/39077)) ([8737e6d](https://github.com/Arize-ai/arize/commit/8737e6d125fe9db07f81dc0479e85a1cc30caa0f))

## [7.29.4](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.29.3...arize-python-sdk/v7.29.4) (2024-12-13)


### 🐛 Bug Fixes

* handle pd.NA type for surrogate explainability ([#39135](https://github.com/Arize-ai/arize/issues/39135)) ([547dc57](https://github.com/Arize-ai/arize/commit/547dc57d85d6a46b6529619bf4868ba8ec9395b3))

## [7.29.3](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.29.2...arize-python-sdk/v7.29.3) (2024-12-07)


### 🐛 Bug Fixes

* Add obj parameter to isinstance in _datetime_to_ns ([#38824](https://github.com/Arize-ai/arize/issues/38824)) ([d5bf94f](https://github.com/Arize-ai/arize/commit/d5bf94f5ee262c1d166f2e05eae74fc678148f23))
* update string type handling for surrogate explainability ([#38895](https://github.com/Arize-ai/arize/issues/38895)) ([3499fa2](https://github.com/Arize-ai/arize/commit/3499fa26d5403a9ea038433366aac7bf3bd4c6a1))

## [7.29.2](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.29.1...arize-python-sdk/v7.29.2) (2024-12-03)


### 🐛 Bug Fixes

* Fix tool calls function arguments validation for output_messages when logging spans as a dataframe ([#38628](https://github.com/Arize-ai/arize/issues/38628)) ([661322d](https://github.com/Arize-ai/arize/commit/661322d801b02f33e9ae65d50549d105768dc485))

## [7.29.1](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.29.0...arize-python-sdk/v7.29.1) (2024-11-27)


### 📚 Documentation

* fix missing classes in api-reference ([#38624](https://github.com/Arize-ai/arize/issues/38624)) ([61019a1](https://github.com/Arize-ai/arize/commit/61019a1212e66e8ae7fefd1939af18aa0ee3cbbe))

## [7.29.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.28.0...arize-python-sdk/v7.29.0) (2024-11-26)


### 🎁 New Features

* **datasets:** log experiment dataframe ([#38573](https://github.com/Arize-ai/arize/issues/38573)) ([9e5ef3c](https://github.com/Arize-ai/arize/commit/9e5ef3c224bcf024225100cf8656845793daa6c1))


### 📚 Documentation

* new two column layout ([#38505](https://github.com/Arize-ai/arize/issues/38505)) ([0a73937](https://github.com/Arize-ai/arize/commit/0a73937a638a524f3cdb819d9b25e8091977a9df))

## [7.28.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.27.2...arize-python-sdk/v7.28.0) (2024-11-25)


### 🎁 New Features

* Increase max character length for multiclass class name to 100 ([#38458](https://github.com/Arize-ai/arize/issues/38458)) ([e4fa486](https://github.com/Arize-ai/arize/commit/e4fa48606a35d11f579fee699d28c35a71312973))

## [7.27.2](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.27.1...arize-python-sdk/v7.27.2) (2024-11-22)


### 📚 Documentation

* Update switcher.json for readthedocs ([#38449](https://github.com/Arize-ai/arize/issues/38449)) ([b1bb67f](https://github.com/Arize-ai/arize/commit/b1bb67fee4b2b05cf9f4a1b349abe807047e8a63))

## [7.27.1](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.27.0...arize-python-sdk/v7.27.1) (2024-11-22)


### 🐛 Bug Fixes

* allow protobuf v5 for readthedocs doc build ([#38445](https://github.com/Arize-ai/arize/issues/38445)) ([9ef6570](https://github.com/Arize-ai/arize/commit/9ef6570f9fdd8d8466e05d9dd0e6a567946ffbf3))

## [7.27.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.26.0...arize-python-sdk/v7.27.0) (2024-11-22)


### 🎁 New Features

* new `log_evaluations_sync` method to public Flight server ([#37834](https://github.com/Arize-ai/arize/issues/37834)) ([86a21ab](https://github.com/Arize-ai/arize/commit/86a21ab405aba90f0568fb29d918902536bf98a4))
* return number of records updated to Flight clients ([#38428](https://github.com/Arize-ai/arize/issues/38428)) ([b92ee44](https://github.com/Arize-ai/arize/commit/b92ee4451c64c0f1ad26dd8c6de5df0a4d2facd0))

### 💫 Code Refactoring

* Dynamic client key verification on method call ([86a21ab](https://github.com/Arize-ai/arize/commit/86a21ab405aba90f0568fb29d918902536bf98a4))

## [7.26.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.25.7...arize-python-sdk/v7.26.0) (2024-11-18)


### 🎁 New Features

* **datasets:** default experiment traces for the same dataset are sent to Arize in 1 traces model/project ([#38010](https://github.com/Arize-ai/arize/issues/38010)) ([c3face4](https://github.com/Arize-ai/arize/commit/c3face43982bbf177aa2e98ae63aec2ad7b920a3))

## [7.25.7](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.25.6...arize-python-sdk/v7.25.7) (2024-11-12)


### ❔ Miscellaneous Chores

* relax `googleapis-common-protos` and `protobuf`  dependencies ([#37823](https://github.com/Arize-ai/arize/issues/37823)) ([d3eb327](https://github.com/Arize-ai/arize/commit/d3eb32715061d83f7e0277b2ba514041641657b2))

## [7.25.6](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.25.5...arize-python-sdk/v7.25.6) (2024-11-12)


### 🐛 Bug Fixes

* limit dataset identifier hash to 8 characters ([#37817](https://github.com/Arize-ai/arize/issues/37817)) ([e16f0f6](https://github.com/Arize-ai/arize/commit/e16f0f60fbcbd0412b09c888e25d278cd660ddce))

## [7.25.5](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.25.4...arize-python-sdk/v7.25.5) (2024-11-05)


### 📚 Documentation

* new api-reference on homepage and new ml methods ([#37587](https://github.com/Arize-ai/arize/issues/37587)) ([0687cbb](https://github.com/Arize-ai/arize/commit/0687cbbbd634620ddc0405ca259f96540b7d6ccc))

## [7.25.4](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.25.3...arize-python-sdk/v7.25.4) (2024-11-02)


### 🔀 Continuous Integration

* Add workflow to ensure switcher versions for read the docs in release PRs ([#37483](https://github.com/Arize-ai/arize/issues/37483)) ([f9d41fe](https://github.com/Arize-ai/arize/commit/f9d41fe27e2d9a65780eb1fb038f251a5f86defa))

## [7.25.3](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.25.2...arize-python-sdk/v7.25.3) (2024-11-02)


### 📚 Documentation

* Add version switcher dropdown to api docs ([#37478](https://github.com/Arize-ai/arize/issues/37478)) ([c07917c](https://github.com/Arize-ai/arize/commit/c07917c11539375cbf9c187b11515d88f855803b))

## [7.25.2](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.25.1...arize-python-sdk/v7.25.2) (2024-11-01)


### 📚 Documentation

* Add switcher to conf.py in api docs ([4f1ae8c](https://github.com/Arize-ai/arize/commit/4f1ae8c655249a63907fd1a76af8b9e1e063f753))
* Improve docstring format for API docs ([#37475](https://github.com/Arize-ai/arize/issues/37475)) ([4f1ae8c](https://github.com/Arize-ai/arize/commit/4f1ae8c655249a63907fd1a76af8b9e1e063f753))

## [7.25.1](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.25.0...arize-python-sdk/v7.25.1) (2024-11-01)


### 📚 Documentation

* Add versions to switcher.json ([#37473](https://github.com/Arize-ai/arize/issues/37473)) ([2cd78f0](https://github.com/Arize-ai/arize/commit/2cd78f07aca545494ca026ecaae980d901056de4))

## [7.25.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.24.3...arize-python-sdk/v7.25.0) (2024-11-01)


### 🎁 New Features

* Add mps as available device for embedding generator ([#37471](https://github.com/Arize-ai/arize/issues/37471)) ([a93d686](https://github.com/Arize-ai/arize/commit/a93d686196841b941d89dc9612e5d9eab998bd7e))

## [7.24.3](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.24.2...arize-python-sdk/v7.24.3) (2024-11-01)


### ❔ Miscellaneous Chores

* fix path for readthedocs.yaml ([#37463](https://github.com/Arize-ai/arize/issues/37463)) ([92ef330](https://github.com/Arize-ai/arize/commit/92ef330e5e39fc0024e7cee9a3764b86244ee2c8))

## [7.24.2](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.24.1...arize-python-sdk/v7.24.2) (2024-11-01)


### ❔ Miscellaneous Chores

* Exclude api_reference directory from build ([#37457](https://github.com/Arize-ai/arize/issues/37457)) ([3e595c3](https://github.com/Arize-ai/arize/commit/3e595c37701e4c7384435657d5f3081fa9d8477e))
* Move api docs to docs/ directory ([#37460](https://github.com/Arize-ai/arize/issues/37460)) ([d7d0c21](https://github.com/Arize-ai/arize/commit/d7d0c21603776fc5899356198535af8013d1d91f))

## [7.24.1](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.24.0...arize-python-sdk/v7.24.1) (2024-11-01)


### 📚 Documentation

* Add api_reference directory ([#37423](https://github.com/Arize-ai/arize/issues/37423)) ([c0d338f](https://github.com/Arize-ai/arize/commit/c0d338fea876a03f5ee7bac087341cb69276f1f3))


### 🎨 Styles

* Use ruff as linter/formatter ([#37414](https://github.com/Arize-ai/arize/issues/37414)) ([95c9a35](https://github.com/Arize-ai/arize/commit/95c9a35a83654ac8847461bf2cbbb063e0abdcd8))


### ❔ Miscellaneous Chores

* Add `.readthedocs.yaml` ([#37455](https://github.com/Arize-ai/arize/issues/37455)) ([13a7ad4](https://github.com/Arize-ai/arize/commit/13a7ad436d810b88de6f0c6a8edc923841e97113))


### 💫 Code Refactoring

* Move arize files into src directory ([#37421](https://github.com/Arize-ai/arize/issues/37421)) ([86d9610](https://github.com/Arize-ai/arize/commit/86d96101ae097b08abaee04e1c97a8ee0c31593f))

## [7.24.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.23.0...arize-python-sdk/v7.24.0) (2024-10-30)


### 🎁 New Features

* **datasets:** support using dataset_name in addition to dataset_id to update/delete/get_versions on a dataset ([#37298](https://github.com/Arize-ai/arize/issues/37298)) ([345a18b](https://github.com/Arize-ai/arize/commit/345a18b42552e5d83c020dd39b639f9b418a7d22))
* **experiment:** support callable functions as experiment evaluators ([#37085](https://github.com/Arize-ai/arize/issues/37085)) ([bee9278](https://github.com/Arize-ai/arize/commit/bee92786d9b5079ea51f8e1335f23a5d5b471ee1)), closes [#35779](https://github.com/Arize-ai/arize/issues/35779)


### 🐛 Bug Fixes

* **experiment:** update parameter mapping in task and evaluate functions ([bee9278](https://github.com/Arize-ai/arize/commit/bee92786d9b5079ea51f8e1335f23a5d5b471ee1))

## [7.23.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.22.6...arize-python-sdk/v7.23.0) (2024-10-24)


### 🎁 New Features

* Adds project_name support to the Tracing SDK, alongside, to replace model_id, which will be deprecated for Tracing  ([#36962](https://github.com/Arize-ai/arize/issues/36962)) ([be3c129](https://github.com/Arize-ai/arize/commit/be3c12900cfc81c8bb983bb139635bc38b5b35f3))
* **experiments:** add exit_on_error flag to run_experiment API ([#36595](https://github.com/Arize-ai/arize/issues/36595)) ([fc860cd](https://github.com/Arize-ai/arize/commit/fc860cd1a92f3205f709824ffcbf4aba69a8eb9f))
* **experiments:** improve task summary formatting ([fc860cd](https://github.com/Arize-ai/arize/commit/fc860cd1a92f3205f709824ffcbf4aba69a8eb9f))


### 🐛 Bug Fixes

* Move NaN check to before copy which fails on NaN values ([#36503](https://github.com/Arize-ai/arize/issues/36503)) ([1f568bd](https://github.com/Arize-ai/arize/commit/1f568bd09b7ce387e0b38ba84a12ed32a026e5e8))


### 💫 Code Refactoring

* **experiments:** replace print with python logging ([fc860cd](https://github.com/Arize-ai/arize/commit/fc860cd1a92f3205f709824ffcbf4aba69a8eb9f))

## [7.22.6](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.22.5...arize-python-sdk/v7.22.6) (2024-10-09)


### 🐛 Bug Fixes

* **experiment:** evaluation result out of order ([#36459](https://github.com/Arize-ai/arize/issues/36459)) ([be484f8](https://github.com/Arize-ai/arize/commit/be484f824082cdf87741dab2dffa4755857b973a))

## [7.22.5](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.22.4...arize-python-sdk/v7.22.5) (2024-10-08)


### 🐛 Bug Fixes

* Improve export of arize tracing data to improve ergonomics of working with data after export ([#33762](https://github.com/Arize-ai/arize/issues/33762)) ([121678d](https://github.com/Arize-ai/arize/commit/121678db9eebca7d775b9665e60998ff2aaec4a6))

## [7.22.4](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.22.3...arize-python-sdk/v7.22.4) (2024-10-02)


### 📚 Documentation

* Update README.md ([#36223](https://github.com/Arize-ai/arize/issues/36223)) ([10195fe](https://github.com/Arize-ai/arize/commit/10195fe23d0448fc54525fc3359688e751384c5f))

## [7.22.3](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.22.2...arize-python-sdk/v7.22.3) (2024-10-02)


### 📚 Documentation

* update readme ([#36212](https://github.com/Arize-ai/arize/issues/36212)) ([37d35e9](https://github.com/Arize-ai/arize/commit/37d35e9bb33d66182c97992b54fe0860eb9ece39))

## [7.22.2](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.22.1...arize-python-sdk/v7.22.2) (2024-10-02)


### 📚 Documentation

* minot update README.md ([#36207](https://github.com/Arize-ai/arize/issues/36207)) ([9ae117a](https://github.com/Arize-ai/arize/commit/9ae117a0327dc4e589266dbae9c69cdf2024b81d))

## [7.22.1](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.22.0...arize-python-sdk/v7.22.1) (2024-10-02)


### 📚 Documentation

* Update README.md ([#36173](https://github.com/Arize-ai/arize/issues/36173)) ([f8c73f6](https://github.com/Arize-ai/arize/commit/f8c73f6ae7df0bf2a6bc67e8d673ab8d5ba5b2a0))

## [7.22.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.21.0...arize-python-sdk/v7.22.0) (2024-09-26)


### 🎁 New Features

* **experiments:** configurable concurrency value for task and evaluator runs ([7bfe7ab](https://github.com/Arize-ai/arize/commit/7bfe7abaa673a7567cc20239ebfc7a437d064fd3))
* **experiments:** configurable otlp endpoint for default experiments traces ([7bfe7ab](https://github.com/Arize-ai/arize/commit/7bfe7abaa673a7567cc20239ebfc7a437d064fd3))
* **experiments:** datasets client experiment dry-run mode ([#35678](https://github.com/Arize-ai/arize/issues/35678)) ([7bfe7ab](https://github.com/Arize-ai/arize/commit/7bfe7abaa673a7567cc20239ebfc7a437d064fd3))

### ❔ Miscellaneous Chores

* Move from setup.cfg to pyproject.toml ([#35423](https://github.com/Arize-ai/arize/issues/35423)) ([ff10ea3](https://github.com/Arize-ai/arize/commit/ff10ea3103025d712e693fac808a0645876220ec))

## [7.21.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.20.1...arize-python-sdk/v7.21.0) (2024-09-13)


### 🎁 New Features

* async run task and evaluator functions ([23f5a21](https://github.com/Arize-ai/arize/commit/23f5a2147eb5c76c9620e592972b3fbadfa11057))
* get experiment data back as a dataframe. ([23f5a21](https://github.com/Arize-ai/arize/commit/23f5a2147eb5c76c9620e592972b3fbadfa11057))
* run experiment with default traces ([#34566](https://github.com/Arize-ai/arize/issues/34566)) ([23f5a21](https://github.com/Arize-ai/arize/commit/23f5a2147eb5c76c9620e592972b3fbadfa11057))

### ❔ Miscellaneous Chores

* change max_chunksize to 2**14 ([#34653](https://github.com/Arize-ai/arize/issues/34653)) ([4cf7c86](https://github.com/Arize-ai/arize/commit/4cf7c862726f1f1c1367b712a9ba3b652c6522e9))

## [7.20.1](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.20.0...arize-python-sdk/v7.20.1) (2024-08-19)


### 🐛 Bug Fixes

* Use numpy `nan` (not `NaN`) for v2 compatibility ([#34274](https://github.com/Arize-ai/arize/issues/34274)) ([c691c31](https://github.com/Arize-ai/arize/commit/c691c31614514cb3d211f9d5aacc28f77cecb579)), closes [#33527](https://github.com/Arize-ai/arize/issues/33527)


### 📚 Documentation

* Add to CHANGELOG for all version 7 ([#34275](https://github.com/Arize-ai/arize/issues/34275)) ([7ac8651](https://github.com/Arize-ai/arize/commit/7ac865135cfea2dd73f9986da4dd3efe1f382ceb)), closes [#34273](https://github.com/Arize-ai/arize/issues/34273)

## [7.20.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.19.0...arize-python-sdk/v7.20.0) (2024-08-16)


### 🎁 New Features

* Enable delayed tags for stream logging ([#34140](https://github.com/Arize-ai/arize/issues/34140)) ([5593127](https://github.com/Arize-ai/arize/commit/559312793b0bff5b21070b87c75d25be30ae2d28))
* Experiment eval metadata ([#34123](https://github.com/Arize-ai/arize/issues/34123)) ([127a9c4](https://github.com/Arize-ai/arize/commit/127a9c42a8f6ed943d2982d924587e92aa4afd55))
* ingest data to arize using space_id ([#33982](https://github.com/Arize-ai/arize/issues/33982)) ([4f349d4](https://github.com/Arize-ai/arize/commit/4f349d47fce675520c54b9d6865cdaa39da7cc54))

## [7.19.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.18.1...arize-python-sdk/v7.19.0) (2024-08-07)


### 🎁 New Features

* Add client to provide public APIs to perform CRUD operations on datasets ([#32096](https://github.com/Arize-ai/arize/issues/32096)) ([512070b](https://github.com/Arize-ai/arize/commit/512070bebad36f11c9e04cb2ab834be125382a6a))
* Allow dataset client to create experiments on datasets ([512070b](https://github.com/Arize-ai/arize/commit/512070bebad36f11c9e04cb2ab834be125382a6a))


## [7.18.1](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.18.0...arize-python-sdk/v7.18.1) (2024-05-22)


### 🐛 Bug Fixes

* Correctly insert default prediction id column using `df.insert()` ([f938d29](https://github.com/Arize-ai/arize/commit/f938d294581d5a2ff07459fdf77708f1358f9b2d))
* Improve error message for type errors for raw data character count ([#31272](https://github.com/Arize-ai/arize/issues/31272)) ([f938d29](https://github.com/Arize-ai/arize/commit/f938d294581d5a2ff07459fdf77708f1358f9b2d))
* Include SHAP value invalid rows if full of nulls in error message ([#31264](https://github.com/Arize-ai/arize/issues/31264)) ([24f079f](https://github.com/Arize-ai/arize/commit/24f079f3613447e43f08efe11238d7068052dcca))
* Remove f-strings from docstrings and place them above arguments ([#31117](https://github.com/Arize-ai/arize/issues/31117)) ([5c812d6](https://github.com/Arize-ai/arize/commit/5c812d67df6599ac4478135ceb0a60ad23832e52))
* Update similarity timestamp validation ([#31125](https://github.com/Arize-ai/arize/issues/31125)) ([1c32c37](https://github.com/Arize-ai/arize/commit/1c32c37456ff960ba1073a042c300751f80d816a))

## [7.18.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.17.1...arize-python-sdk/v7.18.0) (2024-05-15)


### 🎁 New Features

* python exporter embedding similarity search support ([#30921](https://github.com/Arize-ai/arize/issues/30921)) ([3a58f8f](https://github.com/Arize-ai/arize/commit/3a58f8f4498cd70dac0fe61eb1ef2bc64cb4b057))


### 💫 Code Refactoring

* add preprocessing step for similarity search param in flightserver ([#30984](https://github.com/Arize-ai/arize/issues/30984)) ([34e2a96](https://github.com/Arize-ai/arize/commit/34e2a96b85ed87c107d4327c5d5fd671c3397a1f))

## [7.17.1](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.17.0...arize-python-sdk/v7.17.1) (2024-05-10)


### 🐛 Bug Fixes

* Serialization of nested dictionaries ([#30931](https://github.com/Arize-ai/arize/issues/30931)) ([ece89dc](https://github.com/Arize-ai/arize/commit/ece89dcf572cbbd1a78eea78e7d4aac13b083c75))
* Avoid side effects in dictionary fields ([ece89dc](https://github.com/Arize-ai/arize/commit/ece89dcf572cbbd1a78eea78e7d4aac13b083c75))
* Value validation should require dictionaries, not JSON ([ece89dc](https://github.com/Arize-ai/arize/commit/ece89dcf572cbbd1a78eea78e7d4aac13b083c75))

## [7.17.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.16.1...arize-python-sdk/v7.17.0) (2024-05-07)


### 🎁 New Features

* Add session and user ids to spans batch logging ([#30588](https://github.com/Arize-ai/arize/issues/30588)) ([90a0416](https://github.com/Arize-ai/arize/commit/90a0416b8278d7bde3d1636ae2a62566956eecfe))
* Send arize schema as part of the request body ([#30841](https://github.com/Arize-ai/arize/issues/30841)) ([b2f8e67](https://github.com/Arize-ai/arize/commit/b2f8e67c488f419dd95ccbcb2cfc3857fd7d9991))


### 🐛 Bug Fixes

* improve evaluation column naming error message ([267d23d](https://github.com/Arize-ai/arize/commit/267d23d949ad675c105099003861146a9b792a4a))
* relax opentelemetry-semantic-conventions dependency ([#30840](https://github.com/Arize-ai/arize/issues/30840)) ([267d23d](https://github.com/Arize-ai/arize/commit/267d23d949ad675c105099003861146a9b792a4a))
* update URL to model page in logger ([#30591](https://github.com/Arize-ai/arize/issues/30591)) ([5f0ee5a](https://github.com/Arize-ai/arize/commit/5f0ee5a3ccdb689b5e5098bacf439a58b5700b4c))

## [7.16.1](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.16.0...arize-python-sdk/v7.16.1) (2024-04-29)


### 🐛 Bug Fixes

* Add missing `__init__.py` file to tracing validation module ([#30539](https://github.com/Arize-ai/arize/issues/30539)) ([d18f108](https://github.com/Arize-ai/arize/commit/d18f108ebb37b2f4a6add593551703505e472f75))

## [7.16.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.15.0...arize-python-sdk/v7.16.0) (2024-04-24)


### 🎁 New Features

* Add `log_evaluations` method for delayed evaluation logging ([#30179](https://github.com/Arize-ai/arize/issues/30179)) ([0f52763](https://github.com/Arize-ai/arize/commit/0f527630b25686021340fd66680bccf24299f811))
* Fileimporter evaluations updates records ([#30301](https://github.com/Arize-ai/arize/issues/30301)) ([7e1cbf6](https://github.com/Arize-ai/arize/commit/7e1cbf66c6ac11d60bcd56b3319c77c5da8ff448))


### 📚 Documentation

* Add docstring to `log_evaluations` ([0f52763](https://github.com/Arize-ai/arize/commit/0f527630b25686021340fd66680bccf24299f811))
* Add docstring to `log_spans` ([0f52763](https://github.com/Arize-ai/arize/commit/0f527630b25686021340fd66680bccf24299f811))


### 💫 Code Refactoring

* Split `spans` and `evals` validation packages ([#30175](https://github.com/Arize-ai/arize/issues/30175)) ([12efa86](https://github.com/Arize-ai/arize/commit/12efa8676f23709ac6476e4221c997b13af959a0))

## [7.15.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.14.1...arize-python-sdk/v7.15.0) (2024-04-17)


### 🎁 New Features

* Increase embedding raw data character limit ([#30134](https://github.com/Arize-ai/arize/issues/30134)) ([d3e229b](https://github.com/Arize-ai/arize/commit/d3e229ba7f78b9c5a9acc3ee403e085406132e5c))

## [7.14.1](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.14.0...arize-python-sdk/v7.14.1) (2024-04-03)


### 🐛 Bug Fixes

* Allow spaces in eval names ([#29559](https://github.com/Arize-ai/arize/issues/29559)) ([3879502](https://github.com/Arize-ai/arize/commit/387950253828d006936da7653e060a51543d7b29))

## [7.14.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.13.0...arize-python-sdk/v7.14.0) (2024-03-29)


### 🎁 New Features

* Support export of spans from Arize platform ([#29350](https://github.com/Arize-ai/arize/issues/29350)) ([e248248](https://github.com/Arize-ai/arize/commit/e2482489666f68267286f8bfb8efcf917820d720))
* Increase span field validation string length limits ([#29501](https://github.com/Arize-ai/arize/issues/29501))([c32f464](https://github.com/Arize-ai/arize/commit/c32f464f826cfad948e4f5aa0ad3dff84c460cc1))

## [7.13.0](https://github.com/Arize-ai/arize/compare/arize-python-sdk/v7.12.1...arize-python-sdk/v7.13.0) (2024-03-28)


### 🎁 New Features

* Allow sending latent tags without actuals ([#29387](https://github.com/Arize-ai/arize/issues/29387)) ([4c91949](https://github.com/Arize-ai/arize/commit/4c91949bcf861ed98b079953d3210b5276119bca))


### 🐛 Bug Fixes

* use pandas items() vs deprecated iteritems() ([#29384](https://github.com/Arize-ai/arize/issues/29384)) ([0eb377e](https://github.com/Arize-ai/arize/commit/0eb377e6174a9a917ef1e4a579e6874128747a68))

## [7.12.1](https://github.com/Arize-ai/arize/compare/pysdk/7.12.0...arize-python-sdk/v7.12.1) (2024-03-26)


### 💫 Code Refactoring

* **sdk:** Move version to version.py ([#29341](https://github.com/Arize-ai/arize/issues/29341)) ([6e69721](https://github.com/Arize-ai/arize/commit/6e697214ad27e59db7841682465968e37ae51efd))

### ❔ Miscellaneous Chores

* **deps:** Allow pillow version 10+ ([#29376](https://github.com/Arize-ai/arize/issues/29376)) ([6c9e6ed](https://github.com/Arize-ai/arize/commit/6c9e6edefc4adb7a59bc65ac8cf2ab04a2164193))

## [7.12.0](https://github.com/Arize-ai/arize/compare/pysdk/7.11.1...pysdk/7.12.0) (2024-03-23)


### 🎁 New Features

* **evals**: Add evals log spans sdk
* Add certificate file reading to sdk client

### 🐛 Bug Fixes

* Avoid side-effects and correct null validation
* **tracing**: Improve log spans from phoenix
* **tracing**: correct missing value check for explanations
* **tracing**: Import tracing modules dynamically

### 🧪 Tests

* Avoid tracing tests for old python

### 🔀 CI

* Add tracing dependencies to release workflow

## [7.11.1](https://github.com/Arize-ai/arize/compare/pysdk/7.11.0...pysdk/7.11.1) (2024-03-05)


### 🐛 Bug Fixes

* Fix `ImportError` when importing Client from arize.api

## [7.11.0](https://github.com/Arize-ai/arize/compare/pysdk/7.10.2...pysdk/7.11.0) (2024-02-23)


### ❗ Dependency Changes

* Add optional extra dependencies if the Arize package is installed as `pip install arize[NLP_Metrics]`:
  * `nltk>=3.0.0, <4`
  * `sacrebleu>=2.3.1, <3`
  * `rouge-score>=0.1.2, <1`
  * `evaluate>=0.3, <1`
  
### 🎁 New Features

* Add optional strict typing in pandas logger Schema
* Add 0ptional strict typing in record-at-a-time logger


## [7.10.2](https://github.com/Arize-ai/arize/compare/pysdk/7.10.1...pysdk/7.10.2) (2024-02-14)


### 🐛 Bug Fixes

* Address backward compatibility issue for batch logging via Pandas for on-prem customers
* Validate that space and API keys are of string type

## [7.10.1](https://github.com/Arize-ai/arize/compare/pysdk/7.10.0...pysdk/7.10.1) (2024-02-6)


### ❗Dependency Changes:

* Add `deprecated` to our `Tracing` extra requirements. The `deprecated` dependency comes from `opentelemetry-semantic-conventions`, which absence produced an `ImportError`

## [7.10.0](https://github.com/Arize-ai/arize/compare/pysdk/7.9.0...pysdk/7.10.0) (2024-02-1)


### ❗Dependency Updates:

* Relax `MimicExplainer` extra requirements: require only `interpret-community[mimic]>=0.22.0,<1`
 
### 🎁 New Features:

* Add batch ingestion via Pandas DataFrames for `MULTICLASS` model type
* New `TRACING` environment. You can now log spans & traces for your LLM applications into Arize using batch ingestion via Pandas DataFrames
* Removed size limitation on the `Schema`. You can now log wider models (more columns in your DataFrame)
* Prediction ID and Ranking Group ID have an increased character limit from 128 to 512


## [7.9.0](https://github.com/Arize-ai/arize/compare/pysdk/7.8.1...pysdk/7.9.0) (2023-12-28)


### 🎁 New Features:

* New `MULTICLASS` model type available for record-at-a-time ingestion

## [7.8.1](https://github.com/Arize-ai/arize/compare/pysdk/7.8.0...pysdk/7.8.1) (2023-12-18)


### 🐛 Bug Fixes:

* Fix missing columns validation feedback to have repeated columns in the message
* Fix `KeyError` when llm_params is not found in the dataframe. Improved feedback to the user was included.

## [7.8.0](https://github.com/Arize-ai/arize/compare/pysdk/7.7.2...pysdk/7.8.0) (2023-12-13)


### ❗ Dependency Changes

* Updated `pandas` requirement. We now accept pandas `2.x`

### 🎁 New Features

* Enable latent actuals for `GENERATIVE_LLM` models
* Enable feedback when files are too large for better user experience and troubleshooting 

## [7.7.2](https://github.com/Arize-ai/arize/compare/pysdk/7.7.1...pysdk/7.7.2) (2023-11-09)


### 🐛 Bug Fixes:

* Default prediction sent as string for `GENERATIVE_LLM` single-record-logger (before it was incorrectly set as an integer, resulting in it being categorized as prediction score instead of prediction label)

## [7.7.1](https://github.com/Arize-ai/arize/compare/pysdk/7.7.0...pysdk/7.7.1) (2023-11-08)


### 🐛 Bug Fixes:

* Only check the value of `prompt/response` if not `None`

## [7.7.0](https://github.com/Arize-ai/arize/compare/pysdk/7.6.1...pysdk/7.7.0) (2023-11-02)


### 🎁 New Features

* Add `CORPUS` support
* Accept strings for prompt and response
* Make prompt and response optional
* Add support for a list of strings features in single-record-logger

### 🐛 Bug Fixes:

* Avoid creating a view of a Pandas dataframe

## [7.6.1](https://github.com/Arize-ai/arize/compare/pysdk/7.6.0...pysdk/7.6.1) (2023-10-24)


### 🐛 Bug Fixes:

* Add validation on embedding raw data for batch and record-at-a-time loggers
* Raise validation string limits for string fields
* Add truncation warnings for long string fields

## [7.6.0](https://github.com/Arize-ai/arize/compare/pysdk/7.5.1...pysdk/7.6.0) (2023-10-12)


### 🎁 New Features

* Add ability to send features with type list[str]
* Add new fields available to send token usage to Arize, both using our pandas batch logger and the single record logger

## [7.5.1](https://github.com/Arize-ai/arize/compare/pysdk/7.5.0...pysdk/7.5.1) (2023-10-05)


### ❗Dependency Changes

* Require `python>=3.6` (as opposed to `python>=3.8`) for our core SDK. Our extras still require `python>=3.8`. 
* Require `pyarrow>=0.15.0` (as opposed to `pyarrow>=5.0.0`)

### 🐛 Bug Fixes:

* Increase time interval validation from 2 years to 5 years

## [7.5.0](https://github.com/Arize-ai/arize/compare/pysdk/7.4.0...pysdk/7.5.0) (2023-09-02)


### 🎁 New Features

* Add prompt templates and LLM config fields to the single log and pandas batch ingestion. These fields are used in the Arize Prompt Template Playground

### 🐛 Bug Fixes:

* Add a validation check that fails if there are more than 30 embedding features sent

## [7.4.0](https://github.com/Arize-ai/arize/compare/pysdk/7.3.0...pysdk/7.4.0) (2023-08-15)


### 🎁 New Features

* Add filtering via the keyword where to the Exporter client

## [7.3.0](https://github.com/Arize-ai/arize/compare/pysdk/7.2.0...pysdk/7.3.0) (2023-08-01)


### 🎁 New Features

* `AutoEmbeddings` support for any model in the HuggingFace Hub, public or private.
* Add `AutoEmbeddings` UseCase for Object Detection
* Add `EmbeddingGenerator.list_default_models()` method

### Bug Fixes

* Computer Vision `AutoEmbeddings` switched from using `FeatureExtractor`(deprecated from HuggingFace) to `ImageProcessor` class

## [7.2.0](https://github.com/Arize-ai/arize/compare/pysdk/7.1.0...pysdk/7.2.0) (2023-07-22)


### 🎁 New Features

* Authenticating Arize Client using environment variables

### 🐛 Bug Fixes

* Fix permission errors for pandas logging on Windows machines
* Fix enforcement of tags into being strings

## [7.1.0](https://github.com/Arize-ai/arize/compare/pysdk/7.0.6...pysdk/7.1.0) (2023-06-26)


### 🎁 New Features

* Add `Generative_LLM` model-type support for single-record logging

## [7.0.6](https://github.com/Arize-ai/arize/compare/pysdk/7.0.5...pysdk/7.0.6) (2023-06-24)


### ❗Dependency Changes

* Removed dependency on interpret for the MimicExplainer

## [7.0.5](https://github.com/Arize-ai/arize/compare/pysdk/7.0.4...pysdk/7.0.5) (2023-06-23)


### ❗ Dependency Changes

* Add missing dependency for Exporter: tqdm>=4.60.0,<5

### 🐛 Bug Fixes

* Update reserved headers
* **exporter**: Fix progress bar in the Exporter client
* **exporter**: Sort exported dataframe by time
* **exporter**: Add validation check to Exporter client that will fail if start_time > end_time
* **exporter**: Return empty response when an export query returns no data instead of an error.
* **exporter**: Fix the Exporter client returning empty columns in the dataframe if there was no data in them
* Fix incorrect parsing of `GENERATIVE_LLM` model prompt & response fields


## [7.0.4](https://github.com/Arize-ai/arize/compare/pysdk/7.0.3...pysdk/7.0.4) (2023-06-13)


### ❗ Dependency Changes

* Relax protobuf requirements from `protobuf~=3.12` to `protobuf>=3.12, <5`

## [7.0.3](https://github.com/Arize-ai/arize/compare/pysdk/7.0.2...pysdk/7.0.3) (2023-06-02)


### 🎁 New Features

* Add new `ExportClient`, you can now export data from Arize using the Python SDK

### 🐛 Bug Fixes

* Allow `REGRESSION` models to use the `MimicExplainer`
* Remove null value validation for `prediction_label` and `actual_label` from single-record logging
* Add model mapping rules validation for `OBJECT_DETECTION` models

## [7.0.2](https://github.com/Arize-ai/arize/compare/pysdk/7.0.1...pysdk/7.0.2) (2023-05-12)


### ❗ Dependency Changes

* Change optional dependency for `MimicExplainer`, raise the version ceiling of `lightgbm` from `3.3.4` to `4`

### 🐛 Bug Fixes

* Improve error messages around prediction ID, prediction labels, and tags
* Fix predictions sent as scores instead of labels for `NUMERIC` model types
* Add a validation check that will fail if the character limit on tags (1000 max) is exceeded
* Add a validation check that will fail if actuals are sent without prediction ID information (for single-record logging). This would result in a delayed record being sent without a prediction ID, which is necessary for the latent join
* Add a validation check that will fail if the Schema, without prediction columns, does not contain a prediction ID column (for pandas logging). This would result in a delayed record being sent without a prediction ID, which is necessary for the latent join
* Add a validation check that will fail if the Schema points to an empty string as a column name
* Add check for invalid index in AutoEmbeddings: DataFrames must have a sorted, continuous index starting at 0
* Remove label requirements & accept null values on SCORE_CATEGORICAL, NUMERIC, and RANKING models
* Allow feature and tag columns to contain null values for pandas logging
* Allow to send delayed actuals for RANKING models, it is no longer enforced the presence of rank and prediction_group_id columns in the Schema. However, if the columns are sent, they must not have nulls, since we cannot construct predictions with either value null 


## [7.0.1](https://github.com/Arize-ai/arize/compare/pysdk/7.0.0...pysdk/7.0.1) (2023-04-25)

### 🐛 Bug Fixes

* Fix `GENERATIVE_LLM` models being sent as `SCORE_CATEGORICAL` models

## [7.0.0](https://github.com/Arize-ai/arize/compare/pysdk/6.1.3...pysdk/7.0.0) (2023-04-13)


### ⚠ BREAKING CHANGES

* Require `Python >= 3.8` for all extra functionality
* Remove `numeric_sequence` support

### ❗ Dependency Changes

* Add optional extra dependencies if the Arize package is installed as pip install arize[LLM_Evaluation]:

  * nltk>=3.0.0, <4
  * sacrebleu>=2.3.1, <3 
  * rouge-score>=0.1.2, <1
  * evaluate>=0.3, <1

### 🎁 New Features

* Add Object Detection model-type support
* Add Generative LLM model-type support for pandas logging
* Add evaluation metrics generation for Generative LLM models
* Make prediction IDs optional
* Add summarization UseCase to AutoEmbeddings
* Add optional, additional custom headers to Client instantiation
* Add a warning message when only actuals are sent
* Add a descriptive error message when embedding features are sent without a vector
* Add warning when prediction label or prediction ID will be defaulted

### 🐛 Bug Fixes

* A bug causing skipped validation checks when the new REGRESSION and CATEGORICAL model types are selected
* Add a validation check that will fail if the character limit on prediction ID (128 max) is exceeded
* Add a validation check that will fail if there are duplicated columns in the dataframe
* Changed time range requirements to -2/+1 (two years in the past, and 1 future year)
