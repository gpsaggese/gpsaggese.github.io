# Held-out grading pack

Part 1 is the 40 answers to grade. Part 2 is the full text of every decision record they refer to.
Grade each answer against the record named on its row, using Part 2. Do not grade on plausibility.

---

## Part 1 - the 40 answers

### answer_id 1
- **Question:** Why does the project care about object mutability and copying?
- **Decision record to grade against:** `2025-02-06-object_mutability_and_copying`
- **What the answer cites:** 2025-02-06-object_mutability_and_copying, core/common/participant-context-config-core/src/main/java/org/eclipse/edc/participantcontext/config/defaults/store/InMemoryParticipantContextConfigStore.java
- **Answer:**

```
The project permits mutable objects because some objects need modification during their lifetime, with `toBuilder()` providing builder-pattern updates that operate on the original instance. [2025-02-06-object_mutability_and_copying]

The project requires `copy()` to perform a deep copy to prevent unexpected runtime behavior and leave the original instance unmodified. [2025-02-06-object_mutability_and_copying]

Deep copies prevent shared mutable state across an entire object graph, including nested member objects. [2025-02-06-object_mutability_and_copying]

This concern also protects store boundaries, where copied entry maps ensure stored state is not shared with callers in either direction. [core/common/participant-context-config-core/src/main/java/org/eclipse/edc/participantcontext/config/defaults/store/InMemoryParticipantContextConfigStore.java]
```

### answer_id 2
- **Question:** What changed in how tokens are handled?
- **Decision record to grade against:** `2023-12-19-token-handling-refactor`
- **What the answer cites:** 2023-11-27-refactor-protocol-services, 2023-12-19-token-handling-refactor, 2025-08-26-participant-context
- **Answer:**

```
Token generation and verification were refactored to remove inconsistencies and unnecessary complexity, reduce technical debt, and make core token services more reusable. [2023-12-19-token-handling-refactor]  

Security checks were moved to the protocol-services layer so token verification can use request-specific context, such as the current policy. [2023-11-27-refactor-protocol-services]  

`IdentityService` became participant-context aware because token minting and validation may require information associated with the relevant participant context. [2025-08-26-participant-context]
```

### answer_id 3
- **Question:** Why was a default datasource configuration introduced?
- **Decision record to grade against:** `2023-08-01-default-datasource`
- **What the answer cites:** 2023-08-01-default-datasource
- **Answer:**

```
A default datasource configuration was introduced to make simple deployments easier to configure by letting all SQL stores fall back to one common datasource when no store-specific datasource name is configured. [2023-08-01-default-datasource]
```

### answer_id 4
- **Question:** Why was the DataFlowManager inlined?
- **Decision record to grade against:** `2026-01-08-inline-data-flow-manager`
- **What the answer cites:** 2026-01-08-inline-data-flow-manager
- **Answer:**

```
DataFlowManager was inlined because support for multiple `DataFlowController` instances in one runtime was never actually used. [2026-01-08-inline-data-flow-manager]  

The controller-selection mechanism was therefore unnecessary, particularly because the upcoming DataPlane Signaling specification was expected to use one DataPlane protocol, potentially with multiple versions, all managed by a single flow controller. [2026-01-08-inline-data-flow-manager]  

Consequently, DataFlowManager was removed and DataFlowController became a mandatory injectable service. [2026-01-08-inline-data-flow-manager]
```

### answer_id 5
- **Question:** Which policy scope applies to contract agreements?
- **Decision record to grade against:** `2025-04-25-agreement-policy-scope`
- **What the answer cites:** spi/control-plane-spi/src/main/java/org/eclipse/edc/connector/controlplane/contract/spi/policy/ApprovalContractNegotiationPolicyContext.java
- **Answer:**

```
The current contract-agreement approval scope is `approval.contract.negotiation`. [spi/control-plane-spi/src/main/java/org/eclipse/edc/connector/controlplane/contract/spi/policy/ApprovalContractNegotiationPolicyContext.java]
```

### answer_id 6
- **Question:** Why was a default datasource configuration introduced?
- **Decision record to grade against:** `2023-08-01-default-datasource`
- **What the answer cites:** 2023-08-01-default-datasource, spi/core-spi/src/main/java/org/eclipse/edc/transaction/datasource/spi/DataSourceRegistry.java
- **Answer:**

```
A default datasource configuration was introduced to let SQL stores share one common datasource when a store-specific datasource name is not configured. [2023-08-01-default-datasource]  
Previously, each SQL store required a mandatory `edc.datasource.<entity>.name` configuration parameter, plus any relevant connection settings. [2023-08-01-default-datasource]  
Although per-store configuration supports fine-grained deployment, a common default datasource makes simpler scenarios easier to configure. [2023-08-01-default-datasource]  
The common datasource is named `default`, matching `DataSourceRegistry.DEFAULT_DATASOURCE`. [2023-08-01-default-datasource] [spi/core-spi/src/main/java/org/eclipse/edc/transaction/datasource/spi/DataSourceRegistry.java]
```

### answer_id 7
- **Question:** What versioning scheme was chosen for the external APIs?
- **Decision record to grade against:** `2023-11-09-api-versioning`
- **What the answer cites:** 2023-11-09-api-versioning
- **Answer:**

```
External APIs use SemVer semantics, with breaking changes causing a major-version bump and non-breaking or patch changes causing minor or patch bumps. [2023-11-09-api-versioning]

Only the major API version appears in the URL, such as `/api/management/v4/...`. [2023-11-09-api-versioning]

Minor and patch versions are not represented in URLs, and only the latest minor or patch release for a major-version URL is hosted. [2023-11-09-api-versioning]

A single version applies to an entire API, rather than independently versioning its modules or controllers. [2023-11-09-api-versioning]

API versions are independent of the EDC product version. [2023-11-09-api-versioning]

At most two major versions of an API are exposed simultaneously, with the older version marked deprecated and receiving no maintenance. [2023-11-09-api-versioning]
```

### answer_id 8
- **Question:** How does the lib module consolidation affect the build?
- **Decision record to grade against:** `2026-06-18-lib-module-consolidation`
- **What the answer cites:** 2026-06-18-lib-module-consolidation
- **Answer:**

```
The consolidation reduces build, wiring, and publishing overhead by replacing roughly 43 over-granular `*-lib` modules with fewer domain-cohesive libraries. [2026-06-18-lib-module-consolidation]

It removes individually published Maven coordinates for the absorbed modules, which is a breaking change for downstream adopters that depend on those modules directly. [2026-06-18-lib-module-consolidation]

The change is intended to reduce the large publishing cost of publishing every library separately, which had contributed to an approximately 2 hour 45 minute publish time. [2026-06-18-lib-module-consolidation]

The resulting libraries remain an acyclic graph layered above the SPI modules. [2026-06-18-lib-module-consolidation]

Some adopters may receive superfluous code on their classpath after moving to the consolidated libraries. [2026-06-18-lib-module-consolidation]
```

### answer_id 9
- **Question:** Why did the project decide to provide a Helm chart?
- **Decision record to grade against:** `2022-02-14-helm-chart`
- **What the answer cites:** 2022-02-14-helm-chart
- **Answer:**

```
The project provided a Helm chart to deploy the EDC runtime in Kubernetes environments. [2022-02-14-helm-chart]
```

### answer_id 10
- **Question:** How is the project's documentation generated automatically?
- **Decision record to grade against:** `2022-09-23-extract-metamodel-and-autodoc`
- **What the answer cites:** 2022-09-23-extract-metamodel-and-autodoc
- **Answer:**

```
The project’s automatic documentation is generated by the `autodoc` tooling plugin. [2022-09-23-extract-metamodel-and-autodoc]  

The `autodoc` plugin is maintained in a separate GradlePlugins repository and has its own release cycle and versioning scheme. [2022-09-23-extract-metamodel-and-autodoc]  

The plugin is published under the ID `autodoc`. [2022-09-23-extract-metamodel-and-autodoc]
```

### answer_id 11
- **Question:** Which code was affected by removing the DispatcherRegistry?
- **Decision record to grade against:** `2026-06-10-remove-dispatcher-registry`
- **What the answer cites:** 2026-06-10-remove-dispatcher-registry
- **Answer:**

```
The removal affected `RemoteMessageDispatcherRegistry` in `core-spi`, `RemoteMessageDispatcherRegistryImpl` in `runtime-core`, and the `RemoteMessageDispatcher` SPI in `core-spi`. [2026-06-10-remove-dispatcher-registry]  

Code that previously routed through the registry was changed to hold a direct reference to its own dispatcher, with direct calls to `DspHttpRemoteMessageDispatcher` replacing uses of the removed `RemoteMessageDispatcher` SPI where needed. [2026-06-10-remove-dispatcher-registry]  

Callback dispatching was no longer a registry consumer because it had already been replaced by the dedicated `CallbackClient`. [2026-06-10-remove-dispatcher-registry]  

`DspHttpRemoteMessageDispatcherImpl` remains the DSP dispatcher and handles DSP-version multiplexing through `DspProtocolTypeTransformerRegistry` and `DataspaceProfileContextRegistry`. [2026-06-10-remove-dispatcher-registry]
```

### answer_id 12
- **Question:** What changed in how tokens are handled?
- **Decision record to grade against:** `2023-12-19-token-handling-refactor`
- **What the answer cites:** 2023-12-19-token-handling-refactor
- **Answer:**

```
Token generation changed from constructor-injected private keys to accepting a `Supplier<PrivateKey>` for each generation operation. [2023-12-19-token-handling-refactor]

Token validation changed from constructor-injected key resolution and rule registries to accepting a `PublicKeyResolver` and explicit validation rules for each validation operation. [2023-12-19-token-handling-refactor]

Callers now select the public-key-resolution strategy for the current key and context, such as DID resolution, OAuth identity-provider keys, or secure local storage. [2023-12-19-token-handling-refactor]

Validation rules are associated with token types and are resolved per validation operation, alongside default rules that apply to all token types. [2023-12-19-token-handling-refactor]

The explicit rule array remains necessary because context-specific rules, such as audience validation for the current request, cannot be determined from token type alone. [2023-12-19-token-handling-refactor]

Token customization was consolidated around the `TokenDecorator` extension point, and `CredentialsRequestAdditionalParametersProvider` was removed. [2023-12-19-token-handling-refactor]

`JwtDecorator` was renamed to `TokenDecorator`, made a functional interface with default methods, and its implementations create headers or claims. [2023-12-19-token-handling-refactor]

Decorator and validation-rule registry specializations were replaced by generic registries keyed by token type. [2023-12-19-token-handling-refactor]

Clients now consult those registries and supply the applicable decorators and validation rules when invoking token services. [2023-12-19-token-handling-refactor]

Token parameters now treat scope as an ordinary parameter by replacing the `additional` map with a general `parameters` map. [2023-12-19-token-handling-refactor]

The OAuth credentials request no longer has specialized `scope` and `grant_type` fields. [2023-12-19-token-handling-refactor]
```

### answer_id 13
- **Question:** What new state was added to the TransferProcess state machine, and where does it sit in the sequence?
- **Decision record to grade against:** `2022-07-28-transfer-process-new-state`
- **What the answer cites:** 2022-07-28-transfer-process-new-state
- **Answer:**

```
The new state was `PROVISIONING_REQUESTED`, which represents a transfer whose provisioning request was sent but whose asynchronous provisioning has not yet completed. [2022-07-28-transfer-process-new-state]

It sits between `PROVISIONING(200)` and `PROVISIONED(300)`: `PROVISIONING → PROVISIONING_REQUESTED → PROVISIONED`. [2022-07-28-transfer-process-new-state]
```

### answer_id 14
- **Question:** What new state was added to the TransferProcess state machine, and where does it sit in the sequence?
- **Decision record to grade against:** `2022-07-28-transfer-process-new-state`
- **What the answer cites:** 2022-07-28-transfer-process-new-state
- **Answer:**

```
`PROVISIONING_REQUESTED(250)` was added for a transfer whose provisioning request was sent but whose asynchronous provisioning has not yet completed. [2022-07-28-transfer-process-new-state]  

It sits between `PROVISIONING(200)` and `PROVISIONED(300)`: `PROVISIONING → PROVISIONING_REQUESTED → PROVISIONED`. [2022-07-28-transfer-process-new-state]  

The same pattern adds `DEPROVISIONING_REQUESTED(950)` between `DEPROVISIONING(900)` and `DEPROVISIONED(1000)`. [2022-07-28-transfer-process-new-state]
```

### answer_id 15
- **Question:** What problem was the protocol services refactor meant to solve?
- **Decision record to grade against:** `2023-11-27-refactor-protocol-services`
- **What the answer cites:** 2023-11-27-refactor-protocol-services
- **Answer:**

```
The refactor moved JWT verification from the DSP request handler into protocol services because identity-service implementations may require request-specific context that the protocol layer does not have. [2023-11-27-refactor-protocol-services]  

This lets protocol services attach context such as the applicable current policy while verifying a request’s JWT token. [2023-11-27-refactor-protocol-services]  

It also decouples DSP and other protocol handlers from `IdentityService` by passing a `TokenRepresentation` to the service layer instead of a pre-verified `ClaimToken`. [2023-11-27-refactor-protocol-services]
```

### answer_id 16
- **Question:** What alternatives to CEL were considered for policy evaluation, and why were they rejected?
- **Decision record to grade against:** `2026-01-27-adopt-cel-expressions`
- **What the answer cites:** (nothing cited)
- **Answer:**

```
No recorded rationale found.
Sources checked: 2026-01-27-adopt-cel-expressions, README.md, core/common/cel-core/src/main/java/org/eclipse/edc/policy/cel/CelPolicyCoreExtension.java, core/common/cel-core/src/main/java/org/eclipse/edc/policy/cel/function/CelExpressionFunction.java, spi/control-plane-spi/src/main/java/org/eclipse/edc/policy/cel/engine/CelExpressionEngine.java, spi/control-plane-spi/src/main/java/org/eclipse/edc/policy/engine/spi/PolicyContext.java
```

### answer_id 17
- **Question:** Why do transformers need their own versioning scheme?
- **Decision record to grade against:** `2024-11-19-transformer-version-scheme`
- **What the answer cites:** 2024-11-19-transformer-version-scheme
- **Answer:**

```
Transformers need their own versioning scheme because serialization and deserialization changes between DSP versions can be substantial, and DSP versions may not have a direct relationship to one another. [2024-11-19-transformer-version-scheme]

A separate `TypeTransformerRegistry` is therefore created for each context and version, such as `dsp-api:v0.8` and `dsp-api:2024/1`. [2024-11-19-transformer-version-scheme]
```

### answer_id 18
- **Question:** What versioning scheme was chosen for the external APIs?
- **Decision record to grade against:** `2023-11-09-api-versioning`
- **What the answer cites:** 2023-11-09-api-versioning
- **Answer:**

```
External APIs use a single, consistent API-wide SemVer scheme, with only the major version encoded in the URL, such as `/api/management/v4/...`. [2023-11-09-api-versioning]

Minor and patch releases are not represented in URLs, and each major-version URL serves the latest minor/patch release within that major version. [2023-11-09-api-versioning]

The entire Management API shares one version rather than independently versioning modules or controllers. [2023-11-09-api-versioning]

At most two API major versions are exposed simultaneously, with the older version deprecated and receiving no maintenance. [2023-11-09-api-versioning]
```

### answer_id 19
- **Question:** How does the lib module consolidation affect the build?
- **Decision record to grade against:** `2026-06-18-lib-module-consolidation`
- **What the answer cites:** 2026-06-18-lib-module-consolidation
- **Answer:**

```
The consolidation reduces the number of modules by merging roughly 43 over-granular `*-lib` modules into a smaller set of domain-cohesive libraries. [2026-06-18-lib-module-consolidation]  

It reduces build, wiring, and publishing overhead because many of the existing libraries are tiny, historically split, and consumed together. [2026-06-18-lib-module-consolidation]  

Publishing each module individually to Maven Central is cited as a large contributor to the approximately 2-hour-45-minute publishing time, so reducing module count is intended to improve that aspect of the build. [2026-06-18-lib-module-consolidation]  

The resulting libraries remain an acyclic graph layered above the SPI modules. [2026-06-18-lib-module-consolidation]  

The change removes individual published Maven coordinates, making it a breaking change for downstream builds that depend directly on the absorbed modules. [2026-06-18-lib-module-consolidation]  

Downstream adopters may also receive superfluous code on their classpaths after replacing fine-grained dependencies with consolidated libraries. [2026-06-18-lib-module-consolidation]
```

### answer_id 20
- **Question:** Is the Data Plane Selector Manager still in use, and which decision removed it?
- **Decision record to grade against:** `2026-02-10-data-plane-selector-manager-dismission`
- **What the answer cites:** 2026-02-10-data-plane-selector-manager-dismission
- **Answer:**

```
No, the Data Plane Selector Manager has been discontinued and removed from the code base. [2026-02-10-data-plane-selector-manager-dismission]  

The decision that removed it is “Data Plane Selector Manager Dismission,” dated 2026-02-10. [2026-02-10-data-plane-selector-manager-dismission]
```

### answer_id 21
- **Question:** Why was the DataFlowManager inlined?
- **Decision record to grade against:** `2026-01-08-inline-data-flow-manager`
- **What the answer cites:** 2026-01-08-inline-data-flow-manager
- **Answer:**

```
The `DataFlowManager` was inlined because its original purpose of supporting multiple `DataFlowController` instances in one runtime was never meaningfully used. [2026-01-08-inline-data-flow-manager]  

Its controller-selection mechanism was therefore unnecessary, particularly because the upcoming DataPlane Signaling specification is expected to use a single DataPlane protocol, potentially with multiple versions, all managed by one flow controller. [2026-01-08-inline-data-flow-manager]  

The resulting design uses a single `DataFlowController` directly in the runtime. [2026-01-08-inline-data-flow-manager]
```

### answer_id 22
- **Question:** How is the project's documentation generated automatically?
- **Decision record to grade against:** `2022-09-23-extract-metamodel-and-autodoc`
- **What the answer cites:** 2022-09-23-extract-metamodel-and-autodoc
- **Answer:**

```
The `autodoc` tooling generates documentation automatically and is provided as a Gradle plugin. [2022-09-23-extract-metamodel-and-autodoc]  
The plugin must be built and published before EDC builds or publishes because it is needed at EDC build time. [2022-09-23-extract-metamodel-and-autodoc]  
It is published through the Gradle Plugin Portal under the plugin ID `autodoc` and has an independent release cycle and versioning scheme. [2022-09-23-extract-metamodel-and-autodoc]  
The tooling uses runtime-metamodel annotations, including `@Inject`, `@Setting`, and `@Extension`, as compile-time dependencies. [2022-09-23-extract-metamodel-and-autodoc]  
The runtime metamodel is published to Maven Central as `org.eclipse.dataspaceconnector:runtime-metamodel:<VERSION>`, which EDC consumes as a compile-time dependency. [2022-09-23-extract-metamodel-and-autodoc]
```

### answer_id 23
- **Question:** What are the trade-offs of processing protocol messages asynchronously?
- **Decision record to grade against:** `2025-01-28-async-protocol-message-processing`
- **What the answer cites:** 2025-01-28-async-protocol-message-processing
- **Answer:**

```
Asynchronous processing prevents potentially long-running work, such as transfer-process suspension, from blocking the counter-party during a protocol interaction. [2025-01-28-async-protocol-message-processing]

Protocol services can return an ACK transactionally with the state change after validating a message, while managers perform the long-running computation later. [2025-01-28-async-protocol-message-processing]

A sender may treat an operation as completed when it receives the ACK even though the receiving participant still has asynchronous work to perform. [2025-01-28-async-protocol-message-processing]

This approach requires explicit intermediate `*ING` states before manager processing, whereas operations not needing asynchronous work can move directly to `*ED` states. [2025-01-28-async-protocol-message-processing]

GET endpoints must map intermediate `*ING` states to their corresponding protocol-defined completed `*ED` states, such as mapping `TERMINATING` to `TERMINATED`. [2025-01-28-async-protocol-message-processing]
```

### answer_id 24
- **Question:** Which code was affected by removing the DispatcherRegistry?
- **Decision record to grade against:** `2026-06-10-remove-dispatcher-registry`
- **What the answer cites:** 2026-06-10-remove-dispatcher-registry
- **Answer:**

```
The removal affected the `RemoteMessageDispatcherRegistry` SPI in `core-spi`, its `RemoteMessageDispatcherRegistryImpl` implementation in `runtime-core`, and the `RemoteMessageDispatcher` SPI in `core-spi`. [2026-06-10-remove-dispatcher-registry]

Code that previously routed through the registry was changed to retain a direct reference to its own dispatcher, with `RemoteMessageDispatcher` calls replaced by direct calls to `DspHttpRemoteMessageDispatcher` where required. [2026-06-10-remove-dispatcher-registry]

The registry’s dispatcher selection by `message.getProtocol()` was removed because DSP was the sole dispatcher user. [2026-06-10-remove-dispatcher-registry]

Callback code was not part of the remaining migration because PR #5808 had already replaced registry-based callback dispatch with the dedicated `CallbackClient`. [2026-06-10-remove-dispatcher-registry]

DSP-version-specific outbound handling remains in `DspHttpRemoteMessageDispatcherImpl` through `DspProtocolTypeTransformerRegistry` and `DataspaceProfileContextRegistry`. [2026-06-10-remove-dispatcher-registry]
```

### answer_id 25
- **Question:** What changed to allow multiple protocol webhooks?
- **Decision record to grade against:** `2025-01-21-multiple-protocol-webhooks`
- **What the answer cites:** 2025-01-21-multiple-protocol-webhooks
- **Answer:**

```
A `ProtocolWebhookRegistry` replaced the single injected `ProtocolWebhook`, with `registerWebhook(protocol, webhook)` and `resolve(protocol)` operations. [2025-01-21-multiple-protocol-webhooks]  

The registry resolves the webhook at runtime from the user-provided protocol, so each protocol or protocol version can register its own callback-address selection logic. [2025-01-21-multiple-protocol-webhooks]  

For DSP, a separate `ProtocolWebhook` is registered for every supported DSP protocol version. [2025-01-21-multiple-protocol-webhooks]  

`DataService` registration and resolution were also changed to use the input protocol because its `endpointUrl` had previously been configured through the single webhook. [2025-01-21-multiple-protocol-webhooks]
```

### answer_id 26
- **Question:** How does the Accounts API for the SecureTokenService work?
- **Decision record to grade against:** `2024-09-24-sts-accounts-api`
- **What the answer cites:** 2024-09-24-sts-accounts-api
- **Answer:**

```
The SecureTokenService Accounts API is a separately implemented REST API module for administering STS accounts at runtime. [2024-09-24-sts-accounts-api]  

It supports creating, updating, reading, and deleting STS accounts. [2024-09-24-sts-accounts-api]  

The API uses token-based authentication by default, and downstream applications can extend or override that authentication, including through delegated authentication. [2024-09-24-sts-accounts-api]  

The API must not be exposed directly to the internet without additional infrastructure. [2024-09-24-sts-accounts-api]  

It deliberately provides no endpoints for key-pair management. [2024-09-24-sts-accounts-api]  

IdentityHub is responsible for exposing the key-pair control surface through its Identity API and for automatically synchronizing key pairs through `StsAccountProvisioner`. [2024-09-24-sts-accounts-api]  

When STS runs alongside or embedded in IdentityHub, IdentityHub can automatically synchronize its `ParticipantContext` with an STS account. [2024-09-24-sts-accounts-api]  

When STS is deployed standalone, IdentityHub can instead synchronize the `ParticipantContext` and its STS account through this REST Accounts API. [2024-09-24-sts-accounts-api]  

The associated model names were changed from `StsClient` to `StsAccount` and from `StsClientStore` to `StsAccountStore` because “client” could be mistaken for a client used to communicate with the STS token API. [2024-09-24-sts-accounts-api]
```

### answer_id 27
- **Question:** Why do transformers need their own versioning scheme?
- **Decision record to grade against:** `2024-11-19-transformer-version-scheme`
- **What the answer cites:** 2024-11-19-transformer-version-scheme
- **Answer:**

```
Transformers need their own versioning scheme because protocol message serialization and deserialization can change substantially between versions. [2024-11-19-transformer-version-scheme]  
This is particularly applicable to the DSP context, where versions may not have a direct relationship to one another. [2024-11-19-transformer-version-scheme]  
A distinct transformer registry per context and version isolates the transformations required by each protocol version. [2024-11-19-transformer-version-scheme]
```

### answer_id 28
- **Question:** What changed to allow multiple protocol webhooks?
- **Decision record to grade against:** `2025-01-21-multiple-protocol-webhooks`
- **What the answer cites:** 2025-01-21-multiple-protocol-webhooks
- **Answer:**

```
A `ProtocolWebhookRegistry` was introduced so protocols or protocol versions can register and resolve their own `ProtocolWebhook` instances. [2025-01-21-multiple-protocol-webhooks]  
The registry replaces injection of a single `ProtocolWebhook` and resolves the webhook at runtime from the user-provided protocol. [2025-01-21-multiple-protocol-webhooks]  
For DSP, a webhook is registered for every supported DSP protocol version. [2025-01-21-multiple-protocol-webhooks]  
`DataService` endpoint registration and resolution were also changed to depend on the input protocol because the former single webhook had supplied the endpoint URL. [2025-01-21-multiple-protocol-webhooks]
```

### answer_id 29
- **Question:** What improvements were made to end-to-end testing?
- **Decision record to grade against:** `2025-10-22-e2e-testing-improvements`
- **What the answer cites:** 2025-10-22-e2e-testing-improvements
- **Answer:**

```
End-to-end testing gained new components and patterns designed to support full scenarios involving multiple EDC runtimes. [2025-10-22-e2e-testing-improvements]

The new `ComponentRuntimeExtension` provides a fluent way to configure a test runtime’s configuration, modules, customizations, and exposed endpoints. [2025-10-22-e2e-testing-improvements]

A single test class can configure multiple component runtimes, each with independent settings. [2025-10-22-e2e-testing-improvements]

`ComponentRuntimeContext` gives tests and parameter providers access to a runtime’s named endpoints, services, and configuration. [2025-10-22-e2e-testing-improvements]

Custom test utilities, such as management API clients or participant abstractions, can now be injected directly into test methods through builder-registered parameter providers. [2025-10-22-e2e-testing-improvements]

Named endpoints can be registered through `Endpoints`, allowing runtimes to expose dynamically configured HTTP endpoints. [2025-10-22-e2e-testing-improvements]

Endpoint URIs are created lazily and cached, which allows a common endpoint definition to be built separately for multiple runtimes. [2025-10-22-e2e-testing-improvements]

Registered endpoints are automatically translated into runtime configuration using the `web.http.<name>.{port,path}` convention. [2025-10-22-e2e-testing-improvements]

The `@Runtime` parameter annotation disambiguates injection when multiple runtimes can provide the same parameter type. [2025-10-22-e2e-testing-improvements]

These additions reduce the limitations of `RuntimePerClassExtension` for multi-runtime end-to-end tests and replace project-specific test extensions and helper duplication with shared mechanisms. [2025-10-22-e2e-testing-improvements]
```

### answer_id 30
- **Question:** What are the trade-offs of processing protocol messages asynchronously?
- **Decision record to grade against:** `2025-01-28-async-protocol-message-processing`
- **What the answer cites:** 2025-01-28-async-protocol-message-processing, core/control-plane/control-plane-transfer-manager/src/main/java/org/eclipse/edc/connector/controlplane/transfer/process/TransferProcessManagerImpl.java
- **Answer:**

```
- Asynchronous processing prevents potentially long-running operations, such as transfer suspension or resource provisioning, from blocking the counter-party. [2025-01-28-async-protocol-message-processing]  
- It lets the sender treat an interaction as terminated as soon as it receives an ACK, even when the receiving side still has work to complete. [2025-01-28-async-protocol-message-processing]  
- The protocol service can remain limited to validation, state updates, and an ACK that is transactional with the state change. [2025-01-28-async-protocol-message-processing]  
- The trade-off is that protocol completion reported by the interaction can precede completion of the underlying operation. [2025-01-28-async-protocol-message-processing]  
- The system addresses that distinction by storing an in-progress `*ING` state while exposing the corresponding protocol-defined `*ED` status from relevant GET endpoints. [2025-01-28-async-protocol-message-processing]  
- Asynchronous managers require ongoing state-based processing to advance entities through later transitions. [core/control-plane/control-plane-transfer-manager/src/main/java/org/eclipse/edc/connector/controlplane/transfer/process/TransferProcessManagerImpl.java]  
- Progress can be delayed when no work is eligible for transition because the transfer manager waits according to its configured wait strategy before its next iteration. [core/control-plane/control-plane-transfer-manager/src/main/java/org/eclipse/edc/connector/controlplane/transfer/process/TransferProcessManagerImpl.java]
```

### answer_id 31
- **Question:** What improvements were made to end-to-end testing?
- **Decision record to grade against:** `2025-10-22-e2e-testing-improvements`
- **What the answer cites:** 2025-10-22-e2e-testing-improvements, core/common/junit/src/main/java/org/eclipse/edc/junit/annotations/EndToEndTest.java
- **Answer:**

```
End-to-end testing was improved through new reusable components and patterns for EDC-based projects. [2025-10-22-e2e-testing-improvements]

The new `ComponentRuntimeExtension` encapsulates runtime configuration, loaded modules, optional service customizations, and exposed endpoints behind a fluent configuration API. [2025-10-22-e2e-testing-improvements]

`ComponentRuntimeExtension` supports configuring multiple independently configured runtimes within one test class as well as single-runtime tests. [2025-10-22-e2e-testing-improvements]

Registered endpoints are automatically exposed using the `web.http.<name>.{port,path}` configuration convention. [2025-10-22-e2e-testing-improvements]

Endpoint URIs are created lazily when requested and cached for later requests through `LazySupplier`. [2025-10-22-e2e-testing-improvements]

The extension adds parameter-provider support so test methods can receive custom utility or client objects built from a `ComponentRuntimeContext`. [2025-10-22-e2e-testing-improvements]

The `@Runtime` parameter annotation selects the named runtime that should provide an injected parameter when a test contains multiple runtimes. [2025-10-22-e2e-testing-improvements]

These additions address the limitations of `RuntimePerClassExtension` for full multi-runtime scenarios and reduce duplication from project-specific extensions and helper classes such as `Participant`. [2025-10-22-e2e-testing-improvements]

The repository also provides `@EndToEndTest`, which marks a test class as an integration test and applies the JUnit tag `EndToEndTest`. [core/common/junit/src/main/java/org/eclipse/edc/junit/annotations/EndToEndTest.java]
```

### answer_id 32
- **Question:** Why was the data-plane-selector embedded into the control-plane?
- **Decision record to grade against:** `2025-07-09-embed-data-plane-selector`
- **What the answer cites:** 2025-07-09-embed-data-plane-selector
- **Answer:**

```
The data-plane selector was embedded into the control plane because no demonstrated benefit justified maintaining HTTP communication between separately deployable control-plane and selector components. [2025-07-09-embed-data-plane-selector]  

Known projects deployed the selector and control plane together. [2025-07-09-embed-data-plane-selector]  

Embedding it simplified the architecture and reduced maintenance burden, while preserving the option to revisit the boundary later. [2025-07-09-embed-data-plane-selector]
```

### answer_id 33
- **Question:** What alternatives to CEL were considered for policy evaluation, and why were they rejected?
- **Decision record to grade against:** `2026-01-27-adopt-cel-expressions`
- **What the answer cites:** (nothing cited)
- **Answer:**

```
No recorded rationale found.
Sources checked: 2025-04-25-agreement-policy-scope, 2025-05-28-dataspace-profile-context, 2025-08-26-participant-context, 2025-10-15-participant-context-config, 2026-01-27-adopt-cel-expressions, 2026-02-10-data-plane-selector-manager-dismission, 2026-05-11-multi-profile-virtual-connector, 2026-09-22-per-participant-resource-ids, spi/control-plane-spi/src/main/java/org/eclipse/edc/policy/cel/engine/CelExpressionEngine.java, spi/control-plane-spi/src/main/java/org/eclipse/edc/policy/cel/store/CelExpressionStore.java, spi/control-plane-spi/src/main/java/org/eclipse/edc/policy/engine/spi/PolicyEngine.java
```

### answer_id 34
- **Question:** Which policy scope applies to contract agreements?
- **Decision record to grade against:** `2025-04-25-agreement-policy-scope`
- **What the answer cites:** 2025-04-25-agreement-policy-scope
- **Answer:**

```
The `contract.agreement` policy scope applies to contract agreements. [2025-04-25-agreement-policy-scope]
```

### answer_id 35
- **Question:** Why was the data-plane-selector embedded into the control-plane?
- **Decision record to grade against:** `2025-07-09-embed-data-plane-selector`
- **What the answer cites:** 2025-07-09-embed-data-plane-selector
- **Answer:**

```
The data-plane-selector was embedded into the control-plane because maintaining an HTTP communication layer for a potentially separate deployment had no demonstrated benefit. [2025-07-09-embed-data-plane-selector]  
Known projects deployed the control-plane and data-plane-selector together. [2025-07-09-embed-data-plane-selector]  
Embedding it simplified the architecture and reduced maintenance burden while preserving the option to reconsider the boundary later. [2025-07-09-embed-data-plane-selector]
```

### answer_id 36
- **Question:** Why did the project decide to provide a Helm chart?
- **Decision record to grade against:** `2022-02-14-helm-chart`
- **What the answer cites:** 2022-02-14-helm-chart
- **Answer:**

```
The project provides a Helm chart so EDC runtimes can be deployed in Kubernetes environments. [2022-02-14-helm-chart]  

The chart supports configurable runtime images, environment-based configuration, secrets, labels, annotations, and ingress. [2022-02-14-helm-chart]  

It was generated with `helm create` to follow Helm best practices for components, configurability, and ingress definitions. [2022-02-14-helm-chart]
```

### answer_id 37
- **Question:** What problem was the protocol services refactor meant to solve?
- **Decision record to grade against:** `2023-11-27-refactor-protocol-services`
- **What the answer cites:** 2023-11-27-refactor-protocol-services
- **Answer:**

```
The refactor addressed the lack of request-specific context available when JWT verification occurred in the identity service. [2023-11-27-refactor-protocol-services]  
Identity-service implementations may require additional request information, such as the current policy, to verify a JWT correctly. [2023-11-27-refactor-protocol-services]  
It therefore moved security checks into protocol service implementations, where that context can be attached to the request. [2023-11-27-refactor-protocol-services]
```

### answer_id 38
- **Question:** Why does the project care about object mutability and copying?
- **Decision record to grade against:** `2025-02-06-object_mutability_and_copying`
- **What the answer cites:** 2025-02-06-object_mutability_and_copying
- **Answer:**

```
The project allows objects to be mutable because they may need modification during their lifetime, while preserving the builder-pattern style through `toBuilder()` methods that operate on the original instance. [2025-02-06-object_mutability_and_copying]

It requires `copy()` methods to perform deep copies so mutations do not cause unexpected runtime behavior by unintentionally affecting the original object or objects in its graph. [2025-02-06-object_mutability_and_copying]

A deep copy must copy every field and recursively copy member objects as needed, leaving the original instance unmodified. [2025-02-06-object_mutability_and_copying]

The project also cares about this because existing implementations are inconsistent and need harmonization. [2025-02-06-object_mutability_and_copying]
```

### answer_id 39
- **Question:** Is the Data Plane Selector Manager still in use, and which decision removed it?
- **Decision record to grade against:** `2026-02-10-data-plane-selector-manager-dismission`
- **What the answer cites:** 2026-02-10-data-plane-selector-manager-dismission
- **Answer:**

```
No, the Data Plane Selector Manager is no longer in use because it was removed from the code base. [2026-02-10-data-plane-selector-manager-dismission]  
The decision record dated 2026-02-10, `data-plane-selector-manager-dismission`, discontinued the Data Plane Selector Manager. [2026-02-10-data-plane-selector-manager-dismission]
```

### answer_id 40
- **Question:** How does the Accounts API for the SecureTokenService work?
- **Decision record to grade against:** `2024-09-24-sts-accounts-api`
- **What the answer cites:** 2024-09-24-sts-accounts-api
- **Answer:**

```
The SecureTokenService Accounts API is a separate module that administers STS accounts at runtime. [2024-09-24-sts-accounts-api]  

It supports creating, updating, reading, querying, deleting, and rotating client secrets for `StsAccount` records. [2024-09-24-sts-accounts-api]  

`POST /v1/accounts` creates an account and returns the entire `StsAccount`, including its client secret. [2024-09-24-sts-accounts-api]  

The create endpoint generates a client secret when none is supplied. [2024-09-24-sts-accounts-api]  

The client secret cannot be obtained again after account creation. [2024-09-24-sts-accounts-api]  

`PUT /v1/accounts/` updates an existing account. [2024-09-24-sts-accounts-api]  

`GET /v1/accounts/{id}` returns an account by its entity ID but returns only the secret alias rather than the client secret. [2024-09-24-sts-accounts-api]  

`POST /v1/accounts/query` queries accounts using a `QuerySpec` and likewise omits the client secret. [2024-09-24-sts-accounts-api]  

`PUT /v1/accounts/{id}/secret` rotates the client secret using a supplied secret or a randomly generated one. [2024-09-24-sts-accounts-api]  

Secret rotation deletes the old secret from the Vault and replaces it with the new secret. [2024-09-24-sts-accounts-api]  

A failed secret rotation may require manual intervention because Vaults are not transactional resources. [2024-09-24-sts-accounts-api]  

The secret-rotation endpoint returns the current secret alias to assist with such manual intervention. [2024-09-24-sts-accounts-api]  

`DELETE /v1/accounts/{id}` deletes the account and removes its client secret from the Vault. [2024-09-24-sts-accounts-api]  

Deleting an account does not delete its key pair. [2024-09-24-sts-accounts-api]  

The API intentionally provides no key-pair endpoints because IdentityHub is intended to expose the key-pair control surface through its Identity API and automatic `StsAccountProvisioner` synchronization. [2024-09-24-sts-accounts-api]  

When STS runs standalone, IdentityHub can use this REST API to synchronize participant contexts and STS accounts. [2024-09-24-sts-accounts-api]  

The API has its own `accounts` web context with a separate security realm and ingress configuration. [2024-09-24-sts-accounts-api]  

This separation is particularly intended to prevent clashes when STS is embedded in IdentityHub or the connector control plane. [2024-09-24-sts-accounts-api]  

Out of the box, the API uses token-based authentication, which downstream applications can extend or override through delegated authentication. [2024-09-24-sts-accounts-api]  

The API must not be exposed to the internet without additional infrastructure. [2024-09-24-sts-accounts-api]
```

---

## Part 2 - full text of each decision record

### `2022-02-14-helm-chart`

```markdown
# Helm chart

## Decision

A [Helm Chart](https://helm.sh) is provided to be used to deploy the EDC runtime in Kubernetes environments.

### Chart design

The chart is highly configurable:

- Configurable runtime based on Docker image of base EDC, Data Plane Framework Server, or custom runtime.
- Configurable environment variables (as [ConfigMap](https://kubernetes.io/docs/concepts/configuration/configmap/)) for runtime settings, following [12-factor principles](https://12factor.net/config).
- Configurable secrets (injected as environment variables into pods).
- Configurable labels and annotations.
- Configurable ingress.

The chart was generated using `helm create` in order to follow best practice for components, configurability and ingress definitions, and adapted to fit the EDC runtime.

A generic Dockerfile was created that builds a Docker image using any runtime JAR. It is designed to be used as-is and take configuration from environment variables. Alternatively, implementors can extend the Dockerfile to package a configuration file.

### Testing

The chart must be tested in CI, like any other code, to ensure it remains valid as either the chart or EDC code evolves.

A GitHub worklow installs minikube (a local lightweight kubernetes installation) and deploys two releases of the chart, for the Consumer and Provider EDC connector of sample 04.0. The workflow then triggers file copy and verifies that the destination file was created on the Provider pod.
```

### `2022-07-28-transfer-process-new-state`

```markdown
# TransferProcess new "Provisioning Requested" state

## Decision

Since the provisioning phase became "async" with the introduction of the `http-provisioner` extension,
there's the need to introduce a new state that describes a transfer process for which the provisioning has been requested
but it hasn't been completed yet.

## Rationale

The classic provision method (see `S3BucketProvisioner` or `ObjectStorageProvisioner`), despite providing `async` interface,
works in a synchronous way: when the `CompletableFuture` returned by the provisioner completes, this means that the actual
provisioning process completed and the `StateMachineManager` can fetch that `TransferProcess` and continue its processing.
The `http-provisioner` works in a different way: when the `CompletableFuture` completes, this means that the provisioning
has been requested, but it will be completed in the future. At that point the `TransferProcess` should stay in a state
that would make the `StateMachineManager` ignore it, as it would be up to the external provisioner to complete the provisioning
calling back the connector.

The same rationale goes for the `deprovisioning` phase.

## Approach

As we already did for the execution of "asynchronous operations" like contract negotiation, the solution would be to add
a new state that is not processed by the `StateMachineManager`, in this case the state sequence would go:
- `PROVISIONING(200)` (request sent to provisioner) -> `PROVISIONING_REQUESTED(250)` (while the provisioner is working) -> `PROVISIONED(300)`
- `DEPROVISIONING(900)` (request sent to deprovisioner) -> `DEPROVISIONING_REQUESTED(950)` (while the deprovisioner is working) -> `DEPROVISIONED(1000)`

When the `provisionManager.provision` result completes and in the resource manifest there's at least one `ProvisionResponse`
that's `inProcess` then the `TransferProcess` will be put in that `*_REQUESTED` state.

The same approach goes for the `deprovisioning phase`
```

### `2022-09-23-extract-metamodel-and-autodoc`

```markdown
# Automated Documentation Tooling

## Decision

The tooling code for automatic documentation generation ("autodoc",
cf. [this decision record](../2022-08-04-documentation-automation/README.md))
as well as the model code (i.e. the runtime metamodel) will be moved out into
a [new repository](https://github.com/paullatzelsperger/GradlePlugins).

## Rationale

1) `autodoc`
   This feature will be made available through a Gradle plugin, which needs to be available at build time of the EDC
   code. Gradle plugins are published using the [Gradle Plugin Portal](https://plugins.gradle.org/). Therefor the plugin
   needs to be built and published _before_ building/publishing EDC.

2) `runtime-metamodel`
   The `autodoc` feature has compile-time dependencies onto some metamodel annotations, such as `@Inject`, `@Setting`
   , `@Extension` etc., which are also referenced by EDC. Thus, to break a cyclic dependency, the `runtime-metamodel` is
   moved out into the plugin repo as well.

## Approach

- Both these aforementioned modules will be moved out into
  a [new repository](https://github.com/paullatzelsperger/GradlePlugins).
- the `runtime-metamodel` is built and published to MavenCentral at the following:
  coordinates `org.eclipse.dataspaceconnector:runtime-metamodel:<VERSION>`
- the `autodoc` plugin has its own release cycle and versioning scheme, it will be published with the ID `autodoc`
- EDC will henceforth reference the `runtime-metamodel` artifact as compile-time dependency

## Caveats

- there is currently a pending discussion regarding rebranding of EDC, group-ids and the release process etc. Until that
  discussion is finalized, the `runtime-metamodel` will temporarily be available as version `0.0.1-SNAPSHOT`.
- The Gradle plugin does not support SNAPSHOT versions, it will be made available as version `0.0.1`. Every version
  update will follow the SemVer paradigm.
```

### `2023-08-01-default-datasource`

```markdown
# Default Datasource configuration

## Decision

All SQL store extensions, if the specific datasource name is not configured should fall back to the default one.

## Rationale

Each SQL store implementation currently must have at least one mandatory configuration
parameter `edc.datasource.<entity>.name` and then in case additional parameters as `url`, `user`, `password` and so on.

This is powerful for fine-grained configuration and deployment. For simpler cases and scenario all the stores should
default to a common datasource name, that will be easier to configure.

## Approach

All the SQL store extensions will default to a common datasource name defined
in `DataSourceRegistry#DEFAULT_DATASOURCE` (**default**)
and then users can configure a single datasource like this:

```
edc.datasource.default.user=
edc.datasource.default.password=
edc.datasource.default.url=
...
```
```

### `2023-11-09-api-versioning`

```markdown
# Consistent Versioning of external APIs

## Decision

Going forward, all our external APIs will be versioned consistently across all endpoints and controllers. This means,
that the
Management API (to name a prominent example) will encode the same version number consistently across all its existing service endpoint URLs, within a major version.

## Rationale

Currently, every module that contributes an API can have its own versioning model. For example, at the time of writing
some APIs are available under `/v2/...`, some are available under `/v3/...` and some without a version specifier.

This can be confusing to developers who want to consume the API, because they not only need different base paths for
every API, they also need to re-check every endpoint when a new version of EDC is released, because every API can change
individually.

Therefore, we will use consistent versioning across _all_ client-facing APIs. At the time of writing, this includes just
the Management API.

## Approach

### Versioning scheme

Following the general semantics of SemVer, we will distinguish between a breaking change (major version bump) and
non-breaking and patch changes (minor/patch version bump). The major version will be represented in the URL:

```
https://some.host.com/api/management/v4/...
```

This means, client code only needs to be updated on major version changes of an API.

> Only major versions are represented in the URL

> Minor or patch updates will **not** be represented in the URL, and we will **not** host multiple minor/patch versions
> of an API at any given time.

Consequently, when multiple major versions of an API are available, every versioned URL (e.g. `/v3/assets`) effectively
contains the _latest_ version, so for instance `/v3/assets` would effectively point to version `3.1.4` of the Management
API.

> The same exact version is used for the entire Management API, we do **not** version independent modules or controllers

> The version of an API is independent of the version of EDC.

### Delegation mechanism for controllers

Not every endpoint changes from version to version. We will have to make the _same_ controller available
under _multiple_ URL paths as we do not want to duplicate controllers. There are several potential ways we could make
this work:

- Declare the `@Path` as [wildcard](https://docs.oracle.com/javaee/7/api/javax/ws/rs/Path.html)
- implement a custom interceptor, that parses the path and delegates to the correct controller

These are as yet untested and need further investigation with regard to the following aspects:

- do controllers appear as individual endpoints in the OpenAPI documentation?
- is there a significant impact w.r.t. resource consumption and response time?

### Storing and publishing version information

A new endpoint will be available that provides exact information about the version of the API. The path and the response
schema is TBD.

The version of an API must be stored in a file that is available at runtime. Every change to an API must increase that
version property. The `gradle.properties` file would be the obvious choice, however we would have to craft a way to
access that information at runtime.

### Publishing APIs to SwaggerHub

Ultimately, we will move away from publishing our APIs under the EDC version, and will publish them only under their
own version. Every update (major, minor, patch,...) will be published to SwaggerHub.
For this, we will have to update our Swagger-publish workflow quite significantly and read the
API [version information](#storing-and-publishing-version-information).

### Maintenance/deprecation model

As a standard M/O EDC will expose at most two versions of an API at any given time. The older one must be marked
as `deprecated` both in code and in Swagger.

All maintenance (bugfixes, patches, improvements) will **only** be made to the most recent API. Deprecated APIs will
**not** receive any maintenance.
```

### `2023-11-27-refactor-protocol-services`

```markdown
# Protocol Services Refactor

## Decision

Decouple the DSP (or other) protocol from the identity service and move the security checks (`IdentityService#verifyJwtToken`) 
to the protocol service layer.

## Rationale

Implementations of `IdentityService`s may need additional context/request information when verifying the JWT token. At the
DSP (or other protocols) layer we don't have such information. Moving the security checks to the protocol services layer will 
allow us to attach contextual information to a specific request (e.g. current policy if any).

## Approach

We will remove the usage of `IdentityService` from the `DspRequestHandlerImpl` and change the `serviceCall` field in `DspRequest`

from:

```java
BiFunction<I, ClaimToken, ServiceResult<R>> serviceCall;
```
to:
```java
BiFunction<I, TokenRepresentation, ServiceResult<R>> serviceCall;
```

This will impact each method of the three protocol service we have now:

- `CatalogProtocolService`
- `TransferProcessProtocolService`
- `ContractNegotiationProtocolService`

In each implementation of such services, we'd have to call then the `IdentityService` for verifying the JWT token.
```

### `2023-12-19-token-handling-refactor`

```markdown
## Decision

Token generation and verification will be refactored to remove complexity, reduce technical debt, and increase the reusability of core token services.

## Rationale

Token generation and verification have evolved organically over time and contain a number of inconsistencies and unnecessary complexity. This Decision Record details how these code paths will be refactored to provide more streamlined, concise, and consistent token handling services.

## Impact

The refactoring will impact core control plane services as described below.

## Main Refactoring      

The refactoring will be done in seven steps.

### Step 1: Simplify `PrivateKeyResolver` and remove `KeyPairFactory`

The `PrivateKeyResolver` interface contains methods for adding a key parser. This will be decoupled by introducing a  `KeyParserRegistry` that a `PrivateKeyResolver` implementation can use:

```java
@FunctionalInterface
interface KeyParser<T> {

 T parse(String encoded);
 
}

interface KeyParserRegistry {

   <T> void register(Class<T> type, KeyParser<T> parser);

   <T> T parse(Class<T> type, String value);

}
```

 `PrivateKeyResolver` will then be simplified to:

```
@FunctionalInterface
@ExtensionPoint
public interface PrivateKeyResolver {

    @Nullable PrivateKey resolvePrivateKey(String id);

}
```

The `KeyPairFactory` will be removed and replaced by individual resolvers or default creation.
### Step 2: Introduce dynamic key resolution and security contexts

Currently, private key resolution is performed statically at runtime boot. This precludes key rotation without a runtime restart. In addition, static resolution potentially introduces security vulnerabilities by maintaining in-memory references to private key material. To enable key rotation a reduce the chance of key leakage, all private keys will be resolved on demand from secure storage. This will greatly simplify the existing `TokenGenerationService` by making it possible to have one service instance per runtime. Moreover, it will break the implementation coupling EDC identity modules have on `TokenGenerationServiceImpl` and the `jwt-core` module. 

The design of the current EDC token handling is limited by its inability to accommodate the requirements of different token types easily. Specifically, token generation and validation depend on the security context in which an operation is performed. For example, OAuth2 and self-issued token handling have different generation and validation procedures. `TokenGenerationService` and `TokenValidationService` will be refactored to introduce the concept of token types.

### TokenGenerationService

`TokenGenerationService` will be changed to remove the private key parameter from its constructor and instead have a `Supplier<PrivateKey>` passed to it (which may wrap a `PrivateKeyResolver`):

```java
public interface TokenGenerationService {

   Result<TokenRepresentation> generate(Supplier<PrivateKey> keySupplier, JwtDecorator... decorators);

}
```

### TokenValidationService

Many rules that apply to token validation depend on the token type. For example, OAuth token validation requires different rules than self-issued token validation. Validation rules will be associated with a token type and resolved per validation operation (there will also be default rules that apply to all types).  The `TokenValidationService` and `TokenValidationRulesRegistry` will be refactored to accommodate these changes.

`TokenValidationService` will have a `PublicKeyResolver` and `TokenValidationRules` passed when performing validation, rather than `TokenValidationServiceImpl` taking a reference to a `PublicKeyResolver` and the `TokenValidationRulesRegistry` in its constructor. The calling code needs to pass the appropriate `PublicKeyResolver` for a particular key ID - some keys might be resolvable through a DID, some through a well-known URL, some through a vault:

```java
public interface TokenValidationService {

  Result<ClaimToken> validate(TokenRepresentation representation, PublicKeyResolver resolver, TokenValidationRule... rules);

  Result<ClaimToken> validate(@NotNull String token, PublicKeyResolver resolver, TokenValidationRule... rules);
  
}
```

The client that invokes the `TokenValidationService` will be responsible for providing the public key resolver and assembling the rules for the current security context. Public key resolvers will implement different strategies for returning the key:
- IATP - The implementation will resolve key material from a DID
- OAuth - The implementation will use the `IdentityProviderKeyResolver`
- Consumer pull data planes - May resolve from config, a vault, or some other form of secure storage

> Note that the token type cannot be passed to the `TokenValidationService` in place of the array of `TokenValidationRules` since some rules depend on the current security context. For example, audience validation requires access to an audience value tied to the current runtime request.  These rules will typically be lambdas passed to the service.

### `JwtDecoratorRegistry` and `TokenValidationRulesRegistry` 

The `JwtDecoratorRegistry` and `TokenValidationRulesRegistry` specializations (subclasses) will be removed and replaced with the concept of a token type, e.g. OAuth2:

```java
public interface TokenDecoratorRegistry {

  void register(String type, TokenDecorator decorator);
  
  void unregister(String type, TokenDecorator decorator);

  List<TokenDecorator> decoratorsFor(String type);
  
}
```

```java
public interface TokenValidationRulesRegistry {

  void addRule(String type, TokenValidationRule rule);

  List<TokenValidationRule> rulesFor(String types);
  
}
```

The client calling the `TokenGenerationService` or `TokenValidationService` will consult the registry for applicable decorators and rules to pass.

> The DAPs extension will reference an OAuth token type from the OAuth SPI to add its customizations to the registries.

>  `JwtDecorator` will be renamed to `TokenDecorator` and converted to a functional interface with default methods. All implementations will create either headers or claims.
> 

### Step 3: Remove `TokenDecorator` and `CredentialsRequestAdditionalParametersProvider`

Currently, multiple extension points are used to determine the contents of a token, including `TokenDecorator`, `CredentialsRequestAdditionalParametersProvider`, and `TokenDecorator`. The refactoring will converge on `TokenDecorator` as a single extension point.

`CredentialsRequestAdditionalParametersProvider` will be removed.

The `TokenDecorator` extension point is a singleton service invoked at the remote dispatch layer (`DspHttpRemoteMessageDispatcherImpl` ). There is currently one implementation in the DAPs extension. This should be refactored to use a `TokenDecorator`.

To migrate the `TokenDecorator` functionality to `JwtDecorators`, the following changes will be made. 

First, `TokenParameters` should treat scope as a normal parameter (rename `additional` to `parameters`):

```java
    private final Map<String, Object> parameters = new HashMap<>();
    
    private String audience;

    private TokenParameters() {
    }

    public String getAudience() {
        return audience;
    }

    public Map<String, Object> getParameters() {
        return parameters;
    }

```

The `scope` and `grant_type` specializations will then be removed from `Oauth2CredentialsRequest`.

`Oauth2ServiceImpl` can then be simplified: 

```java

    @NotNull
    private Oauth2CredentialsRequest createRequest(TokenParameters parameters, String assertion) {
        return PrivateKeyOauth2CredentialsRequest.Builder.newInstance()
                .url(configuration.getTokenUrl())
                .clientAssertion(assertion)
                .build();
    }
```

> Note that the call to `Oauth2CredentialsRequest.scope()` and the use of `CredentialsRequestAdditionalParametersProvider` is removed in the above example.


The DAPS `DapsTokenDecorator` implementation can then be converted to a `JwtDecorator` and registered for OAuth token types with the `TokenDecoratorRegistry`. 

### Step 4: Remove `JwtUtils`

Remove `JwtUtils` as `TokenGenerationService` can replace it. This is only used in the `DecentralizedIdentityService`, so it can be deprecated and removed when the latter is removed. 

### Step 5: Audience Handling

#### Egress

The DSP layer incorrectly handles the `audience` for token creation. In `DspHttpRemoteMessageDispatcherImpl`:

```java 
var tokenParameters = 
  tokenParametersBuilder.audience(message.getCounterPartyAddress()).build();
```

The audience must be determined by the `IdentityService` implementation. For example, the audience may be mapped from the counterparty id to a DID (`IdentityAndTrustService`) or the counterparty URL (`Oauth2ServiceImpl`). To accommodate these differences, `RemoteMessage` will have a `counterPartyId()` method added:

```java
String getCounterPartyId();
```

Counterparty id can be obtained from the `ContractNegotiation` or `TransferProcess`.

`TokenParameters` will be adjusted to:

- Remove the `audience` property
- Add a `counterPartyId` property
- Add a `counterPartyAddress` property

These will be used by the `IdentityService` implementation to determine the `audience`.

#### Ingress

`IdentityService` implementations are responsible for validating the audience for tokens associated with incoming requests. This will not change. For example, the OAuth2 extension will continue to supply the `Oauth2AudienceValidationRule` to the rules registry for OAuth token types. The  `IdentityAndTrustService` implementation will continue to use the participant id from the `ServiceExtensionContext` to map to a DID.

## Miscellaneous Refactoring

###  `IdentityProviderKeyResolver`

`IdentityProviderKeyResolver` will be refactored to use a builder and remove references to `IdentityProviderKeyResolverConfiguration`.

### `TransferDataPlaneCoreExtension`
 
  The injected `privateKeyResolver` field can be removed as it is unused.
```

### `2024-09-24-sts-accounts-api`

```markdown
# Implementation of a Accounts API for the SecureTokenService

## Decision

An Accounts API for the SecureTokenService (STS) will be implemented in a separate module to manage STS accounts.
In addition, the current class `StsClient` will be renamed to `StsAccount`, and `StsClientStore` to `StsAccountStore` to
avoid confusion.

## Rationale

The STS acts as authorization backend for a CredentialService. In EDC, the STS implementation is designed to be deployed
alongside the IdentityHub and acts as Identity Provider (IdP) and for its Presentation API. Although there is
an [automatic way](https://github.com/eclipse-edc/IdentityHub/pull/458) to
synchronize a IdentityHub `ParticipantContext` and an STS account, there still should be a way to administer (create,
update, read and delete) STS accounts at runtime.

In addition, in cases where STS is deployed as standalone component, the IdentityHub may synchronize the
`ParticipantContext` and the STS account using this Accounts API.

The reason for renaming the `StsClient` is that the term "client" is quite overloaded and could mislead developers into
thinking that it is a "client to communicate with the STS token API".

## Approach

Implement a REST API that has the following endpoints:

### `POST /v1/accounts`

Create a new `StsAccount`. Key pairs must be managed _out-of-band_. If no `client_secret` is provided, one will be
generated. This endpoint returns the _entire_ `StsAccount`, including the `client_secret`. Note that there is **no way**
to obtain the `client_secret` again at a later point in time!

### `PUT /v1/accounts/`

Update an existing `StsAccount`. Note that there is a dedicated endpoint for rotating the `client_secret`.

### `GET /v1/accounts/{id}`

Fetch a particular `StsAccount` by ID. The ID is the entity ID (database ID) of the `StsAccount`. The `client_secret` is
**not** returned, only its alias.

### `POST /v1/accounts/query`

Query STS accounts, taking a `QuerySpec` in the request body. The `client_secret` is **not** returned, only its alias.

### `PUT /v1/accounts/{id}/secret`

Updates the `client_secret`. The new secret alias - and optionally the new secret - are provided in the request body. If
no secret is provided, one is generated at random. The old client secret is deleted from the Vault and replaced with the
new client secret. If the process fails, manual intervention may be necessary, because Vaults are not transactional
resources. This endpoint returns the current `secret_alias` to make that manual intervention easier.

### `DELETE /v1/accounts/{id}`

Deletes a particular account, removes the `client_secret` from the Vault. Note that this does **not** delete the key
pair.

> The `StsClientServiceImpl` will be extended to accommodate this functionality.

### Handling key-pairs

The STS is designed to be used alongside IdentityHub, either as embedded component, or as standalone runtime. In
either case it should be the IdentityHub that exposes the control surface for handling key-pairs through its Identity
API and its internal automatic synchronization mechanism (`StsAccountProvisioner`). For that reason, the STS Accounts
API does not provide any endpoints to handle key pairs.

_Note that if STS is deployed standalone, IdentityHub could use this Accounts API to handle synchronization via REST._

### Web context

A new web context `"accounts"` will be introduced for the STS Accounts API to provide it its own security realm and
ingress configuration. This is particularly important when STS runs as embedded component in IdentityHub or the
connector controlplane to avoid clashes and provide better separation.

### Security

Out-of-the-box, the STS Accounts API utilizes token-based authentication. This can be extended and
overridden in downstream applications, for example using the delegated authentication feature.

> The STS Accounts API should **never** be exposed to the internet without additional infrastructure!
```

### `2024-11-19-transformer-version-scheme`

```markdown
# Transformers versioning scheme

## Decision

We will remove the thrown exception when calling `TypeTransformerRegistry#forContext` on nested TypeTransformerRegistry
for supporting incremental versioning scheme.

## Rationale

The current approach for versioning is to create a new `TypeTransformerRegistry` instance for each context + version.
e.g. in dsp context:

```java
var dspApiTransformerRegistryV08 = transformerRegistry.forContext("dsp-api:v0.8");
var dspApiTransformerRegistryV2024_1 = transformerRegistry.forContext("dsp-api:2024/1");
```

This versioning scheme is well suited for the dsp context where message serialization/deserialization may have substantial changes
between versions and where versions don't have a direct relationship between them.

This approach might not be the best for the management-api context for example, where we usually apply incremental
changes in the form of alpha APIs introducing new fields or changing the shape of existing fields in limited entities,
while preserving the existing fields and their shape in others.

## Approach

By removing the exception when calling `TypeTransformerRegistry#forContext` on a nested context, it will be possible to
create specific versioned context containing only the overridden transformers.

```java
var mgmtContext = transformerRegistry.forContext("management-api");
var mgmtContextV4Alpha = mgmtContext.forContext("V4Alpha");
// override mgmtContext transformer
mgmtContextV4Alpha.registerTransformer();
```
```

### `2025-01-21-multiple-protocol-webhooks`

```markdown
# Multiple Protocol Webhooks

## Decision

We will add capabilities of registering multiple `ProtocolWebhook` for driving the selection
of the `callbackAddress` based on the chosen protocol.

## Rationale

Currently, the `ProtocolWebhook` is a single injectable that is used to determine the `callbackAddress`
to use for a remote protocol request. This is a limitation in cases where multiple protocols or
multiple versions of the same protocol are supported.

## Approach

We will introduce a registry for `ProtocolWebhook`s:

```java
public interface ProtocolWebhookRegistry {

    void registerWebhook(String protocol, ProtocolWebhook webhook);

    ProtocolWebhook resolve(String protocol);
}
```

where each protocol or each protocol version can register its own `ProtocolWebhook`.

The `ProtocolWebhookRegistry` will be injected in replacement of the single `ProtocolWebhook` and
it will be resolved at runtime based on the user provided protocol.

For the current DSP implementation we will register a `ProtocolWebhook` for each
DSP protocol version supported.

### Changes to the Catalog

Currently, the `ProtocolWebhook` is also used to configure the `endpointUrl` of the `DataService`
registered for the connector. Since we might have multiple `ProtocolWebhook` registered, we will
change the registration and resolution of `DataService`s based on the input protocol.
```

### `2025-01-28-async-protocol-message-processing`

```markdown
# Asynchronous protocol message processing

## Decision

On DSP interactions, the computation of potential long-running operations will happen asynchronously, so one participant
that sends, e.g. a `TransferTerminationMessage` can consider it terminated in the very moment it receives an ACK, also
if asynchronous computation is needed on the counter-party side.

## Rationale

Currently, in the `*ProtocolService` we are doing computation that could potentially block the counter-party, e.g. the
suspension of a transfer process. These kind of operations should be done asynchronously by the `*Manager`. 
The `*ProtocolService` should just:
- validate the incoming message.
- if not valid, return `ERROR`
- if valid:
  - if async computation is needed: put the entity in the `*ING` status and let the `*Manager` do the job
  - if async computation is not needed: put the entity in the `*ED` status
  - in every case, return the `ACK`, transactional with the state change

## Approach

Move all the asynchronous computations from the `*ProtocolService` class to the `*Manager`.

Additionally, we'll change the way we are returning the state in the `GET` endpoints for Contract Negotiations and
Transfer Process, as the status returned should map to the protocol defined status. So the `*ING` status must be mapped
to the related `*ED` status.
E.g: if the entity is in the `TERMINATING` status, the `TERMINATED` status should be put in the response.
```

### `2025-02-06-object_mutability_and_copying`

```markdown
# Object mutability and copying

## Decision

Objects _may_ implement a `copy()` method, which creates a deep copy, and a `toBuilder()` method, which returns a
`Builder` that operates on the original instance.

## Rationale

Mutable objects may need to be modified over their lifetime. To keep in line with the builder pattern, those objects may
implement a `toBuilder()` method, that operates on the original instance thus making them mutable.

To avoid unexpected runtime behaviour, all `copy()` implementations must create a deep copy of the original instance.
This typically involves copying the entire object graph.

## Approach

For the `toBuilder()` method, the Builder must have a parameterized constructor, similar to how we already do it for
inherited builders. The new `Builder` operates/modifies the original instance.

```java
public class TheObject {

    // other methods

    public Builder toBuilder() {
        return new Builder(this);
    }

    public static final class Builder {
        private final TheObject instance;

        private Builder(TheObject instance) {
            this.instance = instance;
        }
        // other builder methods
    }
}  
```

The `copy()` method must create a copy of every field, potentially invoking `copy()` of its member objects. Note that
`AnotherObject#copy()` must also create a deep copy of `AnotherObject`. The original instance is left unmodified.

```java
public class TheObject {

    private String aString;
    private AnotherObject anotherObject;
    private int anInt;

    public TheObject copy() {
        return TheObject.Builder.newInstance()
                .aString(this.aString)
                .anotherObject(this.anotherObject.copy())
                .anInt(this.anInt)
                .build();
    }

    //Builder not shown
}
```

In the code base we currently have a bit of a mix of various implementations. These need to be harmonized as well.
```

### `2025-04-25-agreement-policy-scope`

```markdown
# Contract Agreement policy scope

## Decision

We will add a `contract.agreement` policy scope, that will be evaluated by the provider before the automatic agreement.

## Rationale

The negotiation flow is at the moment an automatic one: a negotiation can happen if the `contract.negotiation` policy 
scope evaluation succeeds, or it gets terminated if the evaluation fails.

To implement "manual negotiation approval", the `PendingGuard` service can be used, but this doesn't permit to leverage
on the flexibility and extensibility of the policy engine. 

## Approach

There will be a new policy scope/context to permit the new `PolicyEngine` evaluation, the class will look like:

```java
public class ContractAgreementPolicyContext extends PolicyContextImpl {

    @PolicyScope
    public static final String AGREEMENT_SCOPE = "contract.agreement";

    @Override
    public String scope() {
        return AGREEMENT_SCOPE;
    }
}
```

An additional evaluation of the `PolicyEngine` will be added in the `ProviderContractNegotiationManager` in the
`processRequested` method, so that every negotiation that gets `REQUESTED` can be pass through policy functions:
```java
    @WithSpan
    private boolean processRequested(ContractNegotiation negotiation) {
        var evaluation = policyEngine.evaluate(negotiation.getLastContractOffer().getPolicy(), new ContractAgreementPolicyContext());
        if (evaluation.succeeded()) {
            transitionToAgreeing(negotiation);
        } else {
            negotiation.setPending(true);
            observable.invokeForEach(l -> l.manualInteractionRequired());
            update(negotiation);
        }
    }
```

By doing this in the case the evaluation goes through the behavior will be the same (automatic agreement), otherwise the
negotiation will be put as "pending", that's the flag that prevent it to be taken into consideration from the state
machine.
The `observable` call will be used to generate an event, so that the client could get notified about the negotiation
waiting for manual interaction.


Possible follow up for this proposal would be endpoints and commands to approve or reject the negotiation, but they are
not part of this proposal.
```

### `2025-07-09-embed-data-plane-selector`

```markdown
# Embed `data-plane-selector` into `control-plane`

## Decision

`data-plane-selector` "select" functionality will only be available embedded in the `control-plane`.

## Rationale

At the moment we are maintaining the http communication layer for `data-plane` selection between the `control-plane` and
a potentially independently deployed `data-plane-selector`.
There's no actual demonstration of the usefulness of this separation and all the project we know are actually deploying
them together.
Nothing will stop us in the future to re-think the boundaries again, but at the moment this is a simplification that will
reduce maintenance burden.

## Approach

The implementation of the `select` method in the `RemoteDataPlaneSelectorService` will always return a failed result.
The `/select` endpoint in the `DataplaneSelectorControlApiController` will be removed.
In the `DataPlaneSelectorService` only the `select(@Nullable String selectionStrategy, Predicate<DataPlaneInstance> filter)`
method will remain, the other `select(DataAddress source, String transferType, @Nullable String selectionStrategy)` will
be removed as less flexible and all it's usages can be easily replaced with the first one.
```

### `2025-10-22-e2e-testing-improvements`

```markdown
# E2E Testing Improvements

## Decision

We will provide new components and patterns to improve end-to-end testing capabilities for the EDC based projects.

## Rationale

Currently, we have the `RuntimePerClassExtension` which helps to set up an EDC runtime in process for testing purposes.
While it is useful when testing individual components, it has limitations when it comes to full end-to-end scenarios,
especially when multiple runtimes are involved.

We also built in different EDC projects custom extensions of `RuntimePerClassExtension` for fulfilling specific testing
needs, and accessory classes to facilitate common testing tasks like `Participant`, but this lead to code duplication
and maintenance overhead.

## Approach

When setting an EDC runtime for testing the needed information are:

- Configuration settings (properties)
- Modules to load
- Optional customizations (e.g., mocking certain services)
- Endpoints to expose (e.g., HTTP server)

This is already available in `RuntimePerClassExtension`, but when managing Endpoints, which usually
are information needed for end-to-end testing, it becomes cumbersome.

We will introduce a new testing component `ComponentRuntimeExtension` that encapsulates the above information
and provides a fluent API for configuring a runtime for testing purposes.

This component can be used to set up multiple runtimes in a single test class, each with its own configuration,
but it will also work when testing a single runtime.

```java
public class ComponentRuntimeExtension extends RuntimePerClassExtension {
    protected String name;
    // other internal information 

}
```

with an associated builder:

```java

public class ComponentRuntimeExtension extends RuntimePerClassExtension {

    public static class Builder {

        protected String name;
        protected List<String> modules = new ArrayList<>();
        protected final List<Supplier<Config>> configurationProviders = new ArrayList<>();

        protected Builder() {
        }

        public static Builder newInstance() {
            return new Builder();
        }

        public Builder name(String name) {
            this.name = name;
            return this;
        }

        public Builder modules(String... modules) {
            this.modules.addAll(Arrays.stream(modules).toList());
            return this;
        }

        public Builder configurationProvider(Supplier<Config> configurationProvider) {
            this.configurationProviders.add(configurationProvider);
            return this;
        }

        public ComponentRuntimeExtension build() {
            Objects.requireNonNull(name, "name");

            // logic to consolidate configuration providers

        }

    }
}
```

This will provide fluent API for configuring a runtime and hiding the underlying `EmbeddedRuntime` details,
which handles the bootstrapping.

The `ComponentRuntimeExtension` since it extends `RuntimePerClassExtension` will manage the lifecycle of the runtime,
and it will inject in test methods the runtime services as needed e.g. Vault, Stores, etc.

The `ComponentRuntimeExtension` won't be directly injectable as parameter in test methods, but instead a
`ComponentRuntimeContext` will be provided

```java
public class ComponentRuntimeContext {


    public LazySupplier<URI> getEndpoint(String name) {
        // logic to retrieve the endpoint by name
    }


    public <T> T getService(Class<T> klass) {
        // logic to retrieve the service from the runtime
    }

    public Config getConfig() {
        // logic to retrieve the runtime configuration
    }

} 
```

This context will provide access to the runtime information, including the dynamic endpoints
, available services and configuration.

### Endpoints Configuration

We also need to provide a way to configure dynamic Endpoints that the runtime will expose.
This can be achieved by adding methods to the builder to register endpoints.

```java
public Builder endpoints(Endpoints endpoints) {
    // logic to register the endpoint
    return this;
}
```

with the `Endpoints` class encapsulating the details of the endpoints to be exposed.

```java
public class Endpoints {

    private final Map<String, LazySupplier<URI>> endpoints;

    private Endpoints(Map<String, LazySupplier<URI>> endpoints) {
        this.endpoints = endpoints;
    }

    @Nullable
    public LazySupplier<URI> getEndpoint(String name) {
        return endpoints.get(name);
    }

    public Map<String, LazySupplier<URI>> getEndpoints() {
        return endpoints;
    }

    public static class Builder {
        private final Map<String, Supplier<URI>> endpoints = new HashMap<>();

        private Builder() {

        }

        public static Builder newInstance() {
            return new Builder();
        }

        public Builder endpoint(String name, Supplier<URI> urlSupplier) {
            endpoints.put(name, urlSupplier);
            return this;
        }

        public Endpoints build() {
            var endpoints = this.endpoints.entrySet().stream()
                    .map(entry -> Map.entry(entry.getKey(), new LazySupplier<>(entry.getValue())))
                    .collect(Collectors.toMap(Map.Entry::getKey, Map.Entry::getValue));

            return new Endpoints(endpoints);
        }
    }
}
```

This will allow tests to easily configure and retrieve endpoint information for the runtimes they set up.

```java
 Endpoints ENDPOINTS = Endpoints.Builder.newInstance()
        .endpoint("default", () -> URI.create("http://localhost:" + getFreePort() + "/api"))
        .endpoint("management", () -> URI.create("http://localhost:" + getFreePort() + "/management"))
        .endpoint("control", () -> URI.create("http://localhost:" + getFreePort() + "/control"))
        .endpoint("protocol", () -> URI.create("http://localhost:" + getFreePort() + "/protocol"))
        .build();
```

The `Endpoints` won't be consolidated until the build is called. This will allow usage of common endpoint
across multiple runtimes.

```java
 Endpoints.Builder ENDPOINTS = Endpoints.Builder.newInstance()
        .endpoint("default", () -> URI.create("http://localhost:" + getFreePort() + "/api"))
        .endpoint("management", () -> URI.create("http://localhost:" + getFreePort() + "/management"))
        .endpoint("control", () -> URI.create("http://localhost:" + getFreePort() + "/control"))
        .endpoint("protocol", () -> URI.create("http://localhost:" + getFreePort() + "/protocol"));

var providerEndpoints = ENDPOINTS.build();
var consumerEndpoints = ENDPOINTS.build();
```

Underlying the `LazySupplier` class will ensure that the endpoint URIs are only created when requested
and cached for subsequent calls.

The `ComponentRuntimeExtension` will automatically configure the runtime to expose the registered endpoints

using the convention `web.http.<name>.{port,path}`

### Dynamic Parameters injection

In end-to-end testing scenarios, it's common to have some utility classes that represent participants
or some component and exposes methods to interact with the runtime directly or via REST APIs.
Currently, we do that with custom classes like `Participant` that encapsulate the logic to interact
with the runtime or like we do with the `ManagementEndToEndTestContext`.

To facilitate this, we will introduce a new parameter injection mechanism though the `ComponentRuntimeExtension`
builder that will allow injecting custom classes into test methods by deriving information from the
`ComponentRuntimeContext`.

```java
public <T> Builder paramProvider(Class<T> klass, Function<ComponentRuntimeContext, T> paramProvider) {
    return this;
}
```

When resolving a parameter of type `T`, the `ComponentRuntimeExtension` will use the provided function
to create an instance of `T` using the `ComponentRuntimeContext`.

An example usage would be:

```java

@RegisterExtension
static final RuntimeExtension CONSUMER_RUNTIME = ComponentRuntimeExtension.Builder.newInstance()
        // other configuration
        .paramProvider(ManagementApiClientV4.class, (ctx) -> {
            var participantId = context.getConfig().getString("edc.participant.id");
            return ManagementApiClientV4.Builder.newInstance().participantId(participantId)
                    .controlPlaneManagement(context.getEndpoint("management"))
                    .controlPlaneProtocol(context.getEndpoint("protocol"))
                    .build();
        })
        .build();
 ```

The `ManagementApiClientV4` then can be directly injected into test methods:

```java

@Test
void testManagementApi(ManagementApiClientV4 managementApiClient) {
    // use managementApiClient
}
```

### Multi-Runtime Support

When using multiple `RuntimePerClassExtension` in a single test class, JUnit will not be able to
differentiate which runtime to use for parameter injection if the same type is requested.

We will address this by introducing a new annotation `@Runtime` that can be used to specify
which runtime to use for parameter injection.

The value of the annotation will correspond to the runtime `name` provided
when building the `ComponentRuntimeExtension`.

```java

@Target({ElementType.PARAMETER})
@Retention(RetentionPolicy.RUNTIME)
public @interface Runtime {
    String value();
}
```

This way, when multiple runtimes are present, the test method can specify which runtime to use for a specific parameter.

```java

@Test
void testMultipleRuntimes(@Runtime("consumer") ManagementApiClientV4 consumer,
                          @Runtime("provider") ManagementApiClientV4 provider) {
    // use consumer and provider
}
```

This will be valid for custom parameter providers as well as for built-in services provided by the runtime.
```

### `2026-01-08-inline-data-flow-manager`

```markdown
# Inline DataFlowManager

## Decision

`DataFlowManager` will be removed and there will be a single instance of the `DataFlowController` that could be used by
the runtime.

## Rationale

When it was implemented there was this will to have the possibility to run multiple `DataFlowController`s in the same runtime.
This feature has never really been used, and the selection mechanism is definitely not necessary, especially now with the
upcoming DataPlane Signaling spec: we can foresee that there will be a single DataPlane protocol used, eventually with 
multiple versions, but everything managed by the same flow controller.

## Approach

`DataFlowManager` will be removed, and `DataFlowController` will become an injectable mandatory service.
```

### `2026-01-27-adopt-cel-expressions`

```markdown
# Adopt CEL Expressions for Policy Evaluation

## Decision

The experimental work on Common Expression Language (CEL) for evaluating policy expressions will be adopted as a
first-class feature of EDC core. This means that users will be able to define and evaluate policies using CEL
expressions without requiring custom Java code for policy functions.

## Rationale

Integrating CEL into EDC core offers several advantages:

1. **User-Friendly Policy Definition**: CEL provides a more accessible way for users to define policies dynamically,
   reducing the need for Java coding skills.
2. **Flexibility**: CEL allows for more complex and nuanced policy definitions that can adapt to changing requirements
   without redeploying the EDC runtime.
3. **Performance**: CEL is designed for efficiency, ensuring that policy evaluations remain performant even with complex
   expressions.
4. **Standardization**: Adopting CEL aligns EDC with a widely recognized expression language, promoting consistency and
   interoperability.

## Approach

The original design document is
available [here](https://github.com/eclipse-edc/Virtual-Connector/blob/main/docs/common_expression_language.md) and
outlines the integration of CEL into EDC platform.

Here's the recap of the approach:

1. **CelExpression** Entity: Introduce a new entity to represent CEL expressions associated with atomic constraints.
2. **CelExpressionStore**: Implement a store to manage the persistence of CelExpression entities.
3. **CelExpressionService**: Create a service to handle the creation, retrieval, updating, and deletion of CelExpression
   entities.
4. **CelExpressionEngine**: Develop an engine that utilizes the CEL Java library to evaluate CEL expressions during
   policy evaluation.
5. **Policy Function Integration**: Implement a custom policy function that leverages the `CelExpressionEngine` for
   evaluating policies using CEL syntax.

The CEL based policy evaluation will be integrated alongside existing Java-based policy functions,
and will still be experimental until stabilized in future releases. It will not be included
in the default BOMs at first, and users will need to explicitly include the CEL extension to use this feature.

The Management API for CEL expressions won't be ported at first to EDC core, they will be ported after the stabilization
of the current `v4beta` release of the Management API.
```

### `2026-02-10-data-plane-selector-manager-dismission`

```markdown
# Data Plane Selector Manager Dismission

## Decision

We will discontinue the Data Plane Selector Manager.

## Rationale

The Data Plane Selector Manager takes care to check the heartbeat of the Data Planes with the goal to exclude those data planes
from the pool of available, that affects not only the actual selection of the data planes but also the catalog contents.

Any data plane unavailability shouldn't result in missing contract offers in the catalog.

Eventual observability should be put at the infrastructure level, and hi-availability could be provided through replication
and use of load balancers.

## Approach

The Data Plane Selector Manager will be removed from the code base.
```

### `2026-06-10-remove-dispatcher-registry`

```markdown
# Remove the `DispatcherRegistry`

## Decision

The `RemoteMessageDispatcherRegistry` and its single implementation `RemoteMessageDispatcherRegistryImpl` will be
removed from the codebase. Each messaging sub-system that currently routes through the registry will instead hold a
direct reference to its own dispatcher.

## Rationale

`RemoteMessageDispatcherRegistry` was introduced as a generic routing layer that, in theory, could have dispatched
messages across multiple protocols and transport variants. In practice, it never fulfilled that promise:

- **DSP (DPS)** is the only protocol that ever registered a dispatcher. The registry therefore acts as an indirection
  with a map of exactly one entry.
- **Callbacks** were also routed through the registry, but PR #5808 already replaced that path with a dedicated
  `CallbackClient`, eliminating the last non-DSP consumer.
- **DCP and other message-passing sub-systems** define their own dispatchers directly and never touched the registry.

The registry adds ceremony — callers must pass a `participantContextId` out-of-band, even when it is already embedded
in the message (as the callback case demonstrated, see #5658) — without providing any real abstraction benefit.
Removing it makes the call-graph simpler and easier to follow.

## Approach

### Components to remove

- `RemoteMessageDispatcherRegistry` SPI interface (`core-spi`)
- `RemoteMessageDispatcherRegistryImpl` (`runtime-core`)
- `RemoteMessageDispatcher` SPI interface (`core-spi`), replaced by direct calls to `DspHttpRemoteMessageDispatcher`
  where needed

### Protocol routing

The registry's only runtime behavior was selecting a dispatcher by `message.getProtocol()`. Because there is now a
single DSP dispatcher, this lookup becomes unnecessary.

Multiplexing across DSP versions (currently only `2025/1`, with future versions to follow) is already handled inside
`DspHttpRemoteMessageDispatcherImpl` through two collaborators:

- **`DspProtocolTypeTransformerRegistry`** — resolves the correct transformer registry for the outgoing message's
  protocol string, so each DSP version can produce a differently shaped JSON-LD payload.
- **`DataspaceProfileContextRegistry`** — resolves the active dataspace profile for the protocol, which
  `JsonLdRemoteMessageSerializerImpl` uses to pick the right JSON-LD compaction context.

Adding support for a new DSP version therefore only requires registering a new profile and its transformer set; no
change to the dispatcher or the protocol-routing layer is needed.
```

### `2026-06-18-lib-module-consolidation`

```markdown
# Lib Module Consolidation

## Decision

As a companion to the SPI consolidation (see `2026-06-18-spi-module-consolidation`), we will consolidate the ~43
`*-lib` modules by collapsing over-granular clusters and tiny 1:1 dependency chains into a smaller set of
domain-cohesive libraries.

Unlike the SPI modules, the `lib` modules are _implementation_ libraries — reusable code that registers no extensions —
so this is not an audience-based re-tiering. It is the removal of module boundaries that no longer need to exist. The
notable merges are:

- **`dsp-lib`** — collapse the 13 modules under `data-protocols/dsp/dsp-lib` (the `{catalog, negotiation,
  transfer-process} × {http-api, transform, validation}` matrix, plus `dsp-version-transform-lib`, plus three empty
  umbrella modules) into a single library.
- **`jsonld-lib`** — the JSON / JSON-LD / transform / validation serialization stack.
- **`core-lib`** — all library code that is _generic_ as in: not specific to a connector.
- **`control-plane-lib`** - all library code that is specific to a connector, such as policy engine and evaluator,
  stores, state machines, etc.

We accept that this removes published Maven coordinates and is therefore a breaking change for downstream adopters that
depend on the individual modules directly. We also accept that in some instances adopters will have superfluous code on
their classpath.

## Rationale

The same forces that motivated the SPI consolidation apply to the `lib` tree, which has grown to ~43 modules:

- Many libraries are tiny (several contain a single class or a handful), split along historical lines, and are only ever
  consumed together.
- The split adds build, wiring, and publishing overhead for no separation-of-concerns benefit — publishing every module
  individually to Maven Central is a large part of the ~2:45h publish time we are currently experiencing.
- The `data-protocols/dsp/dsp-lib` tree is the clearest case: a 3×3 matrix of per-message-type × per-concern modules
  (each 1–15 classes, fan-in 2–5) plus **three meta modules that contain no source and are referenced by nothing**
  (fan-in 0). The matrix is only ever assembled as a whole to build the DSP stack.

Collapsing these clusters reduces the module count considerably without losing any meaningful separation: the libraries
still form an acyclic graph layered above the SPI modules.

## Approach

### Target modules and mapping

**Merged libraries** (left: the merge target, right: the modules folded into it):

| Target                  | Absorbs                                                                                                                                                                                                                                                                                                                                                             |
|-------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **`dsp-lib`**           | all 13 `data-protocols/dsp/dsp-lib/*` modules — `dsp-catalog-{http-api,transform,validation}-lib`, `dsp-negotiation-{http-api,transform,validation}-lib`, `dsp-transfer-process-{http-api,transform,validation}-lib`, `dsp-version-transform-lib`, and the three empty meta modules (`dsp-catalog-lib`, `dsp-negotiation-lib`, `dsp-transfer-process-lib`, deleted) |
| **`jsonld-lib`**        | `json-lib`, `json-ld-lib`, `transform-lib`, `validator-lib`                                                                                                                                                                                                                                                                                                         |
| **`core-lib`**          | `query-lib`, `crypto-common-lib`, `keys-lib`, `token-lib`, `encryption-lib`, `auth-authentication-oauth2-lib`, `auth-authorization-oauth2-lib`, `verifiable-credentials-lib`, `decentralized-claims-lib`, `decentralized-claims-sts-remote-lib`,`jersey-providers-lib`, `boot-lib`, `http-lib`, `nats-lib`, `util-lib`, `sql-lib`, `api-lib`, `management-api-lib`  |
| **`control-plane-lib`** | `policy-engine-lib`, `policy-evaluator-lib`, `store-lib`, `control-plane-policies-lib`, `catalog-util-lib`, `control-plane-transfer-provision-lib`, `state-machine-lib`                                                                                                                                                                                             |

**Left standalone**: `jws2020-lib` because it is constrained by a dependency onto the `:extensions:common:json-ld`.
This is a known issue and should be addressed in a future iteration, at which point the `jws2020-lib` can be folded into
`core-lib`.
```
