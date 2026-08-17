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


import tempfile
from unittest.mock import patch

import pytest

from lighteval.models.endpoints.litellm_model import LiteLLMClient, LiteLLMModelConfig
from lighteval.utils.imports import is_package_available


class TestLiteLLMModelConfig:
    def test_default_request_options(self):
        config = LiteLLMModelConfig(model_name="openai/gpt-4o")

        assert config.concurrent_requests == 10
        assert config.api_max_retry == 8
        assert config.api_retry_sleep == 1.0
        assert config.api_retry_multiplier == 2.0
        assert config.api_retry_max_sleep == 64.0

    def test_request_options_are_configurable(self):
        config = LiteLLMModelConfig(
            model_name="openai/gpt-4o",
            concurrent_requests=32,
            api_max_retry=2,
            api_retry_sleep=0.5,
            api_retry_multiplier=3.0,
            api_retry_max_sleep=4.0,
        )

        assert config.concurrent_requests == 32
        assert config.api_max_retry == 2
        assert config.api_retry_sleep == 0.5
        assert config.api_retry_multiplier == 3.0
        assert config.api_retry_max_sleep == 4.0


@pytest.mark.skipif(not is_package_available("litellm"), reason="litellm is not installed")
class TestLiteLLMClientRetries:
    @pytest.mark.parametrize("api_retry_max_sleep, expected_sleeps", [(4.0, [1.0, 2.0, 4.0]), (1.5, [1.0, 1.5, 1.5])])
    def test_retry_backoff_is_capped_by_config(self, api_retry_max_sleep, expected_sleeps):
        with tempfile.TemporaryDirectory() as cache_dir:
            client = LiteLLMClient(
                LiteLLMModelConfig(
                    model_name="openai/gpt-4o",
                    api_max_retry=len(expected_sleeps),
                    api_retry_sleep=1.0,
                    api_retry_multiplier=2.0,
                    api_retry_max_sleep=api_retry_max_sleep,
                    cache_dir=cache_dir,
                )
            )

        sleeps = []
        with (
            patch("litellm.completion", side_effect=RuntimeError("API is down")),
            patch("lighteval.models.endpoints.litellm_model.supports_reasoning", return_value=False),
            patch("lighteval.models.endpoints.litellm_model.time.sleep", side_effect=sleeps.append),
        ):
            client._LiteLLMClient__call_api_parallel(
                prompts=[[{"role": "user", "content": "What is 2+2?"}]],
                return_logits=False,
                max_new_tokens=10,
                num_samples=1,
            )

        assert sleeps == expected_sleeps
