# UpdateClientCertificateInput

A change to a custom endpoint integration's TLS client certificate (mTLS). PEM only. The certificate, key, and passphrase are write-only.  Payload requirements: - Send `certificate_pem` and `private_key_pem` together to replace the material. Both are required when no certificate is stored yet. - Omit both to keep the stored material and change only the scope flags. - Set at least one scope flag to true. - Each scope flag needs an `https://` URL for its endpoint. - `apply_to_token_endpoint` needs `OAUTH2_CLIENT_CREDENTIALS` auth. - The integration must not be enabled for agents.  A request that breaks one of these rules returns `400`. Rejected material (for example a key that does not match the certificate, or an expired certificate) returns `400` with a `code`. 

## Properties

Name | Type | Description | Notes
------------ | ------------- | ------------- | -------------
**certificate_pem** | **str** | The client certificate in PEM, followed by any intermediate certificates (write-only, never returned). At most 64 KiB and 10 certificates. | [optional] 
**private_key_pem** | **str** | The private key for the client certificate in PEM: RSA (2048 to 4096 bits) or EC (P-256 or P-384), optionally encrypted (write-only, never returned). At most 16 KiB. | [optional] 
**private_key_passphrase** | **str** | Passphrase for an encrypted &#x60;private_key_pem&#x60; (write-only). Used once to decrypt the key and never stored. Defaults to none. | [optional] 
**apply_to_token_endpoint** | **bool** | Present the certificate to the OAuth 2.0 token endpoint. Requires &#x60;OAUTH2_CLIENT_CREDENTIALS&#x60; auth. | 
**apply_to_model_endpoint** | **bool** | Present the certificate to the model endpoint at &#x60;base_url&#x60;. | 

## Example

```python
from arize._generated.api_client.models.update_client_certificate_input import UpdateClientCertificateInput

# TODO update the JSON string below
json = "{}"
# create an instance of UpdateClientCertificateInput from a JSON string
update_client_certificate_input_instance = UpdateClientCertificateInput.from_json(json)
# print the JSON string representation of the object
print(UpdateClientCertificateInput.to_json())

# convert the object into a dict
update_client_certificate_input_dict = update_client_certificate_input_instance.to_dict()
# create an instance of UpdateClientCertificateInput from a dict
update_client_certificate_input_from_dict = UpdateClientCertificateInput.from_dict(update_client_certificate_input_dict)
```
[[Back to Model list]](../README.md#documentation-for-models) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to README]](../README.md)


