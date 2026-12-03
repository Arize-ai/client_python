# ClientCertificateErrorCode

Why uploaded client certificate material was rejected. More values may be added. - `TOO_LARGE`: a field is over its size limit. - `NOT_PEM`: a field is not PEM. - `BINARY_FORMAT`: a field holds DER or PKCS#12. Convert it to PEM. - `KEY_IN_CERTIFICATE_FIELD`, `CERTIFICATE_IN_KEY_FIELD`: the two fields are swapped. - `MULTIPLE_KEYS`: `private_key_pem` holds more than one key. - `ENCRYPTED_KEY_NEEDS_PASSPHRASE`, `WRONG_PASSPHRASE`: the passphrase is missing or wrong. - `UNSUPPORTED_KEY_ENCRYPTION`: the key is encrypted with an unsupported scheme or cost. - `KEY_DOES_NOT_MATCH`: the key does not belong to any certificate in `certificate_pem`. - `LEAF_IS_CA`: the certificate is a CA certificate. - `LEAF_KEY_USAGE`: the certificate's key usage does not allow digital signatures. - `EXPIRED`, `NOT_YET_VALID`: the certificate is outside its validity period. - `UNSUPPORTED_KEY_TYPE`, `WEAK_KEY`: the key is not RSA 2048 to 4096 bits, or EC P-256 or P-384. 

## Enum

* `TOO_LARGE` (value: `'TOO_LARGE'`)

* `NOT_PEM` (value: `'NOT_PEM'`)

* `BINARY_FORMAT` (value: `'BINARY_FORMAT'`)

* `KEY_IN_CERTIFICATE_FIELD` (value: `'KEY_IN_CERTIFICATE_FIELD'`)

* `CERTIFICATE_IN_KEY_FIELD` (value: `'CERTIFICATE_IN_KEY_FIELD'`)

* `MULTIPLE_KEYS` (value: `'MULTIPLE_KEYS'`)

* `ENCRYPTED_KEY_NEEDS_PASSPHRASE` (value: `'ENCRYPTED_KEY_NEEDS_PASSPHRASE'`)

* `WRONG_PASSPHRASE` (value: `'WRONG_PASSPHRASE'`)

* `UNSUPPORTED_KEY_ENCRYPTION` (value: `'UNSUPPORTED_KEY_ENCRYPTION'`)

* `KEY_DOES_NOT_MATCH` (value: `'KEY_DOES_NOT_MATCH'`)

* `LEAF_IS_CA` (value: `'LEAF_IS_CA'`)

* `LEAF_KEY_USAGE` (value: `'LEAF_KEY_USAGE'`)

* `EXPIRED` (value: `'EXPIRED'`)

* `NOT_YET_VALID` (value: `'NOT_YET_VALID'`)

* `UNSUPPORTED_KEY_TYPE` (value: `'UNSUPPORTED_KEY_TYPE'`)

* `WEAK_KEY` (value: `'WEAK_KEY'`)

[[Back to Model list]](../README.md#documentation-for-models) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to README]](../README.md)


