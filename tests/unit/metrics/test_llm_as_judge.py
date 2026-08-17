# MIT License

# Copyright (c) 2024 The HuggingFace Team

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.


from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import pytest

from lighteval.metrics.utils.llm_as_judge import JudgeLM, LitellmBackendOptions
from lighteval.utils.imports import is_package_available


ERROR_MESSAGE = "ERROR: Failed to get response from the API."


def judge_template(question, options=None, answer=None, gold=None, **kwargs):
    return [{"role": "user", "content": question}]


def make_litellm_judge(**backend_options) -> JudgeLM:
    return JudgeLM(
        model="openai/gpt-4o",
        templates=judge_template,
        process_judge_response=lambda response: response,
        judge_backend="litellm",
        # Disable caching so the judge does not write a litellm disk cache during tests
        backend_options={"caching": False, **backend_options},
    )


class TestLitellmBackendOptions:
    def test_default_request_options(self):
        options = LitellmBackendOptions()

        assert options.concurrent_requests == 10
        assert options.api_max_retry == 3
        assert options.api_retry_sleep == 1.0

    def test_request_options_are_configurable(self):
        options = LitellmBackendOptions(concurrent_requests=32, api_max_retry=5, api_retry_sleep=0.25)

        assert options.concurrent_requests == 32
        assert options.api_max_retry == 5
        assert options.api_retry_sleep == 0.25

    def test_unknown_option_is_rejected(self):
        with pytest.raises(TypeError):
            LitellmBackendOptions(unknown_option=1)


@pytest.mark.skipif(not is_package_available("litellm"), reason="litellm is not installed")
class TestLitellmJudgeRequests:
    @pytest.mark.parametrize("api_max_retry, api_retry_sleep", [(1, 0.0), (4, 0.25)])
    def test_retries_follow_backend_options(self, api_max_retry, api_retry_sleep):
        judge = make_litellm_judge(api_max_retry=api_max_retry, api_retry_sleep=api_retry_sleep)
        sleeps = []

        with (
            patch("litellm.completion", side_effect=RuntimeError("API is down")) as completion,
            patch("litellm.supports_reasoning", return_value=False),
            patch("lighteval.metrics.utils.llm_as_judge.time.sleep", side_effect=sleeps.append),
        ):
            _, _, responses = judge.evaluate_answer_batch(
                questions=["What is 2+2?"], answers=["4"], options=[None], golds=[None]
            )

        assert completion.call_count == api_max_retry
        assert sleeps == [api_retry_sleep] * api_max_retry
        assert responses == [ERROR_MESSAGE]

    def test_concurrent_requests_sizes_the_thread_pool(self):
        judge = make_litellm_judge(concurrent_requests=7, api_max_retry=1, api_retry_sleep=0.0)

        with (
            patch("litellm.completion", side_effect=RuntimeError("API is down")),
            patch("litellm.supports_reasoning", return_value=False),
            patch("lighteval.metrics.utils.llm_as_judge.time.sleep"),
            patch("lighteval.metrics.utils.llm_as_judge.ThreadPoolExecutor", wraps=ThreadPoolExecutor) as thread_pool,
        ):
            judge.evaluate_answer_batch(questions=["What is 2+2?"], answers=["4"], options=[None], golds=[None])

        thread_pool.assert_called_once_with(7)
