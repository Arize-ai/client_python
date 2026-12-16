# ApiKeyStatus

Current status of the API key. - ACTIVE - The key is valid for use. - EXPIRED - The key's `expires_at` has passed and it is no longer valid. It was not revoked. - REVOKED - The key has been revoked and is no longer valid. A revoked key reports `REVOKED`   even if its `expires_at` has also passed. 

## Enum

* `ACTIVE` (value: `'ACTIVE'`)

* `EXPIRED` (value: `'EXPIRED'`)

* `REVOKED` (value: `'REVOKED'`)

[[Back to Model list]](../README.md#documentation-for-models) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to README]](../README.md)


