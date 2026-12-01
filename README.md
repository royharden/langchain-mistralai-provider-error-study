# Mistral provider error study

This offline diagnostic shows how LangChain's ChatMistralAI distinguishes HTTP status failures from connection failures. It also checks malformed responses and a successful response. An in-process HTTP transport supplies synthetic responses and counts attempts.

| Scenario | Observed behavior on the pinned build |
| --- | --- |
| Handled HTTP status | A typed provider error after one attempt |
| Unmapped HTTP status | The original HTTP status error after one attempt |
| Connection failure | A second attempt after the configured backoff |
| Malformed response | A decoding or role-conversion error after one attempt |
| Valid response | An assistant message after one attempt |

The test that deliberately expects a rate-limit retry checks that the diagnostic rejects that expectation with one attempt.

## Reproduce the study

Use a Python environment with Python 3.10 or later. Install the Mistral integration from the exact checkout in these setup commands. They use public package and source hosts during dependency setup.

~~~sh
git clone https://github.com/langchain-ai/langchain.git upstream
git -C upstream checkout --detach 5b0aeb7637fc415eb408dc31523609272bbb38e1
python -m pip install ./upstream/libs/partners/mistralai langchain-core==1.7.3 httpx==0.28.1 tenacity==9.2.1
~~~

Run the study from this repository with the environment active. The tests compare the installed integration module with the pinned checkout and use an in-process transport throughout. A provider account is unnecessary.

~~~sh
python -m unittest -v test_provider_error
python -m provider_error_lab --report
~~~

The checked-out integration declares version 1.1.6. Its chat_models.py differs from the file at the earlier 1.1.6 release tag. Use the October source commit to reproduce these observations. [October source pin](https://github.com/langchain-ai/langchain/commit/5b0aeb7637fc415eb408dc31523609272bbb38e1) · [1.1.6 release](https://github.com/langchain-ai/langchain/releases/tag/langchain-mistralai%3D%3D1.1.6)

## Attribution

This diagnostic comes from the PortfolioBuilder W95 study. It calls the separately distributed LangChain Mistral integration and HTTPX. LangChain, Inc. retains copyright and the MIT notices for the integration and core. HTTPX uses the BSD 3-Clause license. Tenacity uses Apache 2.0. [LangChain notice](https://github.com/langchain-ai/langchain/blob/5b0aeb7637fc415eb408dc31523609272bbb38e1/LICENSE) · [Mistral integration notice](https://github.com/langchain-ai/langchain/blob/5b0aeb7637fc415eb408dc31523609272bbb38e1/libs/partners/mistralai/LICENSE) · [HTTPX license](https://github.com/encode/httpx/blob/0.28.1/LICENSE.md) · [Tenacity license](https://github.com/jd/tenacity/blob/9.2.1/LICENSE)
