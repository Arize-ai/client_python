# CreateClientCertificateInput

A TLS client certificate for a custom endpoint integration (mTLS). PEM only. The certificate, key, and passphrase are write-only.  Payload requirements: - Set at least one scope flag to true. - Each scope flag needs an `https://` URL for its endpoint. - `apply_to_token_endpoint` needs `OAUTH2_CLIENT_CREDENTIALS` auth. - The integration must not be enabled for agents.  A request that breaks one of these rules returns `400`. Rejected material (for example a key that does not match the certificate, or an expired certificate) returns `400` with a `code`. 

## Properties

Name | Type | Description | Notes
------------ | ------------- | ------------- | -------------
**certificate_pem** | **str** | The client certificate in PEM, followed by any intermediate certificates (write-only, never returned). At most 64 KiB and 10 certificates. | 
**private_key_pem** | **str** | The private key for the client certificate in PEM: RSA (2048 to 4096 bits) or EC (P-256 or P-384), optionally encrypted (write-only, never returned). At most 16 KiB. | 
**private_key_passphrase** | **str** | Passphrase for an encrypted &#x60;private_key_pem&#x60; (write-only). Used once to decrypt the key and never stored. Defaults to none. | [optional] 
**apply_to_token_endpoint** | **bool** | Present the certificate to the OAuth 2.0 token endpoint. Requires &#x60;OAUTH2_CLIENT_CREDENTIALS&#x60; auth. | 
**apply_to_model_endpoint** | **bool** | Present the certificate to the model endpoint at &#x60;base_url&#x60;. | 

## Example

```python
from arize._generated.api_client.models.create_client_certificate_input import CreateClientCertificateInput

# TODO update the JSON string below
json = "{}"
# create an instance of CreateClientCertificateInput from a JSON string
create_client_certificate_input_instance = CreateClientCertificateInput.from_json(json)
# print the JSON string representation of the object
print(CreateClientCertificateInput.to_json())

# convert the object into a dict
create_client_certificate_input_dict = create_client_certificate_input_instance.to_dict()
# create an instance of CreateClientCertificateInput from a dict
create_client_certificate_input_from_dict = CreateClientCertificateInput.from_dict(create_client_certificate_input_dict)
```
[[Back to Model list]](../README.md#documentation-for-models) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to README]](../README.md)


