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

from lighteval.models.dummy.dummy_model import DummyModel, DummyModelConfig
from lighteval.tasks.requests import Doc
from lighteval.tasks.tasks.wikitext import wikitext_prompt


def test_loglikelihood_rolling_on_perplexity_doc(tmp_path):
    """Perplexity tasks (here wikitext:103:document_level) put the whole text in `query`
    and leave `choices` empty, so the baseline must not iterate over `choices`."""
    model = DummyModel(config=DummyModelConfig(seed=42, cache_dir=str(tmp_path)))
    doc = wikitext_prompt(
        {"page": " Robert Boulter is an English film , television and theatre actor . \n"},
        task_name="wikitext:103:document_level",
    )

    (response,) = model.loglikelihood_rolling([doc])

    assert len(response.logprobs) == 1
    assert response.logprobs[0] < 0


def test_loglikelihood_rolling_with_choices(tmp_path):
    model = DummyModel(config=DummyModelConfig(seed=42, cache_dir=str(tmp_path)))
    doc = Doc(task_name="task", query="query", choices=["a", "b"], gold_index=0)

    (response,) = model.loglikelihood_rolling([doc])

    assert len(response.logprobs) == 2
