---
slug: measure-retrieval-before-prompting
title: Before tuning the prompt, measure the retrieval. My medical RAG went from 78% to 98%
excerpt: A retrieval-augmented assistant can only answer from the passages it is handed. I measured that step on its own with 50 hand-written questions, and it changed which design I shipped.
tags: Machine Learning, RAG, LLM, NLP, Embeddings, MLOps
readTimeMinutes: 7
indexForRag: true
---

The course version of this project (in the UT Austin Post-Graduate Program in AI & Machine Learning)
built a medical question-answering assistant: split a medical manual into chunks, embed them, and
let a language model answer from the closest ones. The notebook judged the result by reading a few
answers. When I rebuilt it as a public service, I wanted a number I could trust, and the first one
worth having isn't about the language model at all.
[Try the assistant](https://srikarbolleddu.com/projects/ai-powered-chat-application#demo) or
[read the code](https://github.com/srikarbolleddu/ml-medical-chat).

## The corpus: public-domain health information

The course used a copyrighted medical manual, which I can't publish. Instead the assistant answers
from [MedlinePlus](https://medlineplus.gov/), the U.S. National Library of Medicine's consumer
health encyclopedia. Its health topic summaries are public domain and published daily as XML:
1,011 English topics, about 2.1 million characters.

## Why measure retrieval separately

A RAG answer has two failure points:

1. **Retrieval** hands the model the wrong passages, so even a perfect model can't answer.
2. **Generation** gets the right passages and still writes something wrong.

Most demos only look at the final answer, so a retrieval failure shows up as "the model is
hallucinating", and the fix people reach for is a longer prompt. Retrieval is also the easy part to
measure: for a question, did the right topic come back?

## A test set nobody can game

I wrote 50 questions by hand, **in everyday words, the way people actually ask**, and paired each
with the MedlinePlus topics that answer it:

```json
{"q": "Why does it burn when I pee?", "topics": ["Urinary Tract Infections"]}
{"q": "What can I eat to get more sunshine vitamin?", "topics": ["Vitamin D", "Vitamin D Deficiency"]}
```

The tempting shortcut is to have an LLM generate questions from each passage. Those questions reuse
the passage's own words, so any retriever looks great on them. Hand-written questions don't share
the corpus's vocabulary, and real users won't either.

## Keywords vs embeddings, and passage size

I compared BM25 keyword search with embeddings from
[bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) (a 33M-parameter model, run with
ONNX Runtime), at three passage sizes:

| Retrieval | Right topic first | Right topic in top 4 |
|---|---|---|
| **Embeddings, 900-char passages** | **74%** | **98%** |
| Embeddings, 400-char passages | 64% | 96% |
| Embeddings, 2,000-char passages | 72% | 90% |
| Keywords (BM25), 900-char passages | 44% | 78% |

Three lessons:

- **Embeddings win by 20 points.** "Why does it burn when I pee?" shares no words with "urinary
  tract infection". Embeddings find it; keyword search returns *Gout* and *Eye Care*.
- **Passage size is a real setting.** Small passages lose context: a paragraph that says "this
  condition" no longer says which one. Large passages blur several ideas into one vector. About 900
  characters, a few paragraphs, did best, and I prefix every passage with its topic's title so even
  a mid-topic paragraph says what it's about.
- **"Top 4" is a choice too.** More passages raise the chance the answer is in there (top 1: 74%,
  top 4: 98%) but give the model more to read and more room to wander. The assistant uses 4.

One question still misses, and the demo lists it: "thick silvery scales on the elbows and knees"
retrieves *Psoriatic Arthritis* but not *Psoriasis*. Publishing the misses keeps the headline
number honest.

## No vector database

3,231 passages times 384 numbers is under 5 MB. Search is one matrix multiply:

```python
scores = self.vectors @ query_vector  # every vector has length 1, so this is cosine similarity
```

That fits inside the Lambda container, costs nothing when idle, and has nothing to keep in sync.
A vector database earns its keep at millions of passages, not thousands.

## Safety before the model

A health assistant must never be what stands between someone and emergency help. Before any
retrieval or model call, a deliberately broad check catches emergencies and self-harm and returns a
fixed message (911, 988, Poison Control). A false alarm costs one sentence; a miss could cost far
more. After that:

- The model may answer **only from the numbered passages** and must cite them as `[1]`, `[2]`.
- It never diagnoses or doses, and says "I don't have information on that" when the passages
  don't answer.
- If the model is unavailable, the API still returns the passages, so you can see where an answer
  would have come from.

## Keeping the API key out of everything

The language model runs on Groq's free tier. The key lives in AWS Systems Manager Parameter Store
as an encrypted parameter, created by hand in the console. The function has permission to read
exactly that one parameter. The key is never in the code, the CI logs, the Terraform state or the
function's configuration.

## Takeaways

1. **Measure retrieval on its own.** If the right passage isn't retrieved, no prompt can fix it.
2. **Write the test questions yourself,** in users' words. Generated questions flatter the
   retriever.
3. **Tune passage size and k with data,** not defaults.
4. **Put safety checks before the model,** and make the fallback useful.

[Try the assistant](https://srikarbolleddu.com/projects/ai-powered-chat-application#demo) ·
[Read the code](https://github.com/srikarbolleddu/ml-medical-chat)

*Project from the UT Austin Post-Graduate Program in AI & Machine Learning, rebuilt on public-domain
MedlinePlus health topic summaries (U.S. National Library of Medicine). Not medical advice.*
