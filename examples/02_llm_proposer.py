"""Use a language model as a graph proposer.

``LLMGraphProposer`` works with any callable ``llm(prompt) -> str``.  Here a
stand-in function returns canned answers with typical LLM mistakes so that the
example runs offline; replace ``fake_llm`` with a call to your model, e.g.::

    def llm(prompt: str) -> str:
        return my_client.generate(prompt)   # any chat / completion API

The LLM samples are combined with a data-driven PC graph (requires
``pip install causalagent[discovery]``) and their majority graph, which is the
proposal pool used in the graph benchmark.
"""

import importlib.util

import numpy as np
import pandas as pd

from causalagent import CausalAgent, EnsembleProposer, LLMGraphProposer, PCProposer

rng = np.random.default_rng(1)
n = 3000
age = rng.normal(size=n)
income = 0.5 * age + rng.normal(size=n)
training = 0.6 * income + 0.4 * age + rng.normal(size=n)
skills = 0.8 * training + rng.normal(size=n)
earnings = 0.7 * skills + 0.5 * income + 0.3 * age + rng.normal(size=n)
df = pd.DataFrame(dict(age=age, income=income, training=training, skills=skills, earnings=earnings))

ANSWERS = [
    "age -> income\nincome -> training\ntraining -> skills\nskills -> earnings\nincome -> earnings",
    "1. Age -> Training\n2. Training -> Earnings\n3. Income -> Earnings",
    '{"edges": [["income", "training"], ["training", "skills"], ["skills", "earnings"], '
    '["age", "earnings"], ["earnings", "income"]]}',  # contains a reversed edge
]


def fake_llm(prompt: str, sample: int) -> str:
    return ANSWERS[sample % len(ANSWERS)]


llm = LLMGraphProposer(
    fake_llm,
    descriptions={"training": "participation in a job-training programme", "earnings": "annual earnings"},
    domain="labour economics",
    n_samples=3,
)
print(llm.build_prompt(list(df.columns)), "\n")

proposers = [llm]
if importlib.util.find_spec("causallearn"):
    proposers.append(PCProposer(alpha=0.01))
pool = EnsembleProposer(*proposers, majority_of=[0])  # majority graph of the LLM samples

result = CausalAgent().run(df, pool, treatment="training", outcome="earnings")
print(result.summary())
print("\nLLM parsing diagnostics:", llm.diagnostics_)
print("true effect of training on earnings: 0.8 * 0.7 = 0.56")
