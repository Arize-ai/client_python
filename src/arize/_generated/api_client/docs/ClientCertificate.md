# ClientCertificate

The TLS client certificate a custom endpoint integration presents (mTLS). Only metadata is returned: the certificate, the private key, and its passphrase are write-only. Leaf fields describe the first certificate of the stored chain.

## Properties

Name | Type | Description | Notes
------------ | ------------- | ------------- | -------------
**subject** | **str** | Subject distinguished name of the leaf certificate. | 
**issuer** | **str** | Issuer distinguished name of the leaf certificate. | 
**serial_number** | **str** | Serial number of the leaf certificate, in hexadecimal. | 
**fingerprint_sha256** | **str** | SHA-256 fingerprint of the leaf certificate, as colon-separated hexadecimal. | 
**valid_from** | **datetime** | Start of the leaf certificate&#39;s validity period. | 
**expires_at** | **datetime** | End of the leaf certificate&#39;s validity period. | 
**apply_to_token_endpoint** | **bool** | Whether the certificate is presented to the OAuth 2.0 token endpoint. Only true for &#x60;OAUTH2_CLIENT_CREDENTIALS&#x60; auth. | 
**apply_to_model_endpoint** | **bool** | Whether the certificate is presented to the model endpoint at &#x60;base_url&#x60;. | 
**has_private_key** | **bool** | Whether a private key is stored (the key itself is never returned). | 

## Example

```python
from arize._generated.api_client.models.client_certificate import ClientCertificate

# TODO update the JSON string below
json = "{}"
# create an instance of ClientCertificate from a JSON string
client_certificate_instance = ClientCertificate.from_json(json)
# print the JSON string representation of the object
print(ClientCertificate.to_json())

# convert the object into a dict
client_certificate_dict = client_certificate_instance.to_dict()
# create an instance of ClientCertificate from a dict
client_certificate_from_dict = ClientCertificate.from_dict(client_certificate_dict)
```
[[Back to Model list]](../README.md#documentation-for-models) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to README]](../README.md)


