# OneNLP

[Website](https://recursiveai.org/onenlp/) · [Docs](https://recursiveai.org/onenlp/docs/) · [Cookbook](https://recursiveai.org/onenlp/cookbook/)

**Natural language processing in pure C# for .NET: tokenizers that match
Hugging Face byte for byte, language identification, dates, money and units
resolved to values, and tagging, parsing and entities: ten languages
with small fast models, 84 with the large one.** spaCy-style analysis without Python, native code or model
downloads: the models ship as NuGet packages, and everything is NativeAOT
and trim clean.

[![NuGet](https://img.shields.io/nuget/v/RecursiveAI.OneNlp)](https://www.nuget.org/packages/RecursiveAI.OneNlp)
[![.NET 10](https://img.shields.io/badge/.NET-10.0-512BD4)](#install)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue)](#license)

| Job | OneNLP | What you would otherwise use |
|---|---|---|
| Tokenizers (WordPiece, BPE, Unigram, Tiktoken) | Same IDs, offsets and text as Hugging Face `tokenizers` and `tiktoken` on 12 model families; as fast or faster on all 47 timed rows | Microsoft.ML.Tokenizers |
| Language identification, 75 languages | 98.0% on sentences against 95.8%; 7 to 28 times faster; loads in 10 ms against 3.9 s | Lingua (.NET, high accuracy) |
| Numbers, money, units and dates in 10 languages | Exact-span F1 94–99 against 45–60 on hand-labelled sets; 48 times faster in English | Microsoft.Recognizers.Text |
| Tags, lemmas, parses and entities | Within noise of, or ahead of, spaCy trained on the same data on the gated treebank and entity rows; the few rows behind are listed | spaCy (Python) |

Every row, with its interval, the method and the rows OneNLP loses, is in
[the results table](docs/results-table.md).

## Why OneNLP

- **Exact where exactness is possible.** Tokenizers load `tokenizer.json`,
  SentencePiece `.model`, `vocab.txt` and `.tiktoken` files and give the
  same token IDs as the Python libraries, so token counts and budgets agree
  with the model you call.
- **Values, not just spans.** "the first Monday after Easter 2027" becomes
  a date, "$5m" becomes 5,000,000 USD, in English, French, German, Spanish,
  Portuguese, Italian, Dutch, Turkish, Hindi and Chinese. The rules are
  data, per language.
- **Models you add like any package.** Three sizes: a fast model per
  language (ten languages, 80 to 160 MB each), one distilled multilingual
  model that is more accurate (nine languages), and a large multilingual
  model (84 languages, about 3.5 GB). Sentence embeddings too
  (bge-small, multilingual-e5-small).
  Without a model, the verbs that need one throw an exception naming the
  package to add. Nothing is ever downloaded.
- **Offsets into your string.** Every token, sentence and entity points
  back into the text you passed in (UTF-16 offsets).
- **Trainable.** Every neural part (tagger, parser, lemmatizer, entity
  recognizer, text classifier, span categorizer) trains through the same
  public API that trained the shipped models, on OneModel.

## Install

```sh
dotnet add package RecursiveAI.OneNlp
dotnet add package RecursiveAI.OneNlp.Models.English    # a model package per language you analyze
```

The namespace is `RecursiveAI.OneNlp`. Target framework `net10.0`. The core
package (tokenizers, segmentation, matchers, recognizers, language ID)
needs no model; [model packages](docs/model-packages.md) lists the rest.

## Quick start

With the two packages above (entities and the parse come from the English
model):

```csharp
using RecursiveAI.OneNlp;

string text = "Marie Curie moved to Paris in 1891. She sold the house for $450,000.";

// Language, entities, and the parse; every offset points into your string.
Console.WriteLine(Nlp.DetectLanguage(text));
foreach (Span e in Nlp.Entities(text)) Console.WriteLine($"{e.Label} {e} at {e.StartChar}");
Doc doc = Nlp.Analyze("Marie Curie moved to Paris.");
Console.WriteLine(string.Join(" ", doc.Select(t => $"{t}/{t.Pos}/{t.Lemma}/{t.Dep}")));

// Money, numbers, units and dates resolved to values.
foreach (Quantity q in Nlp.Quantities(text)) Console.WriteLine($"{q.Kind} {q.Value} {q.Currency}");
DateRange? when = Nlp.ParseDate("the first Monday after Easter 2027", DateTimeOffset.Now);
Console.WriteLine($"{when?.Start:yyyy-MM-dd}");
```

It prints:

```
en
PER Marie Curie at 0
LOC Paris at 21
Marie/PROPN/Marie/nsubj Curie/PROPN/Curie/flat moved/VERB/move/root to/ADP/to/case Paris/PROPN/Paris/obl ./PUNCT/./punct
Money 450000 USD
2027-03-29
```

A Hugging Face tokenizer, no model package needed:

```csharp
using RecursiveAI.OneNlp.Tokenizers;

Tokenizer tokenizer = Tokenizer.FromFile("tokenizer.json");   // e.g. bert-base-uncased's
int count = tokenizer.CountTokens("How long is this text, in tokens?");
```

## Where to go

- **Start here:** [reads like](docs/reads-like.md) shows the `Nlp` verbs next
  to Apple's NaturalLanguage, `Pipeline` next to spaCy and `Tokenizer` next
  to Hugging Face `tokenizers`; [contracts](docs/contracts.md) are the rules
  every component follows.
- **Moving from another library:** [Catalyst](docs/migration/catalyst.md),
  [Microsoft.Recognizers.Text](docs/migration/recognizers-text.md),
  [Lingua](docs/migration/lingua.md),
  [Microsoft.ML.Tokenizers](docs/migration/ml-tokenizers.md).
- **Components:** [tokenizers](docs/parity.md), [segmentation](docs/segmentation.md),
  [Matcher and EntityRuler](docs/matching.md), [recognizers](docs/recognizers.md),
  [language ID](docs/language-id.md), [the parser](docs/parser.md),
  [embeddings](docs/embeddings.md), [classification](docs/classification.md),
  [open-type entities](docs/open-ner.md), [serialization](docs/json-format.md).
- **Models:** [model packages](docs/model-packages.md), [the fast tier](docs/fast-tier.md),
  [the distilled tier](docs/distilled-tier.md), [the accurate tier](docs/accurate-tier.md),
  [training and recipes](docs/training.md).
- **Evidence:** [the results table](docs/results-table.md) (including the
  known gaps), [speed and full results](docs/results.md),
  [how things are measured](docs/measurement.md).
- **Building from source:** [docs/building.md](docs/building.md).
- **What changed:** [CHANGELOG.md](CHANGELOG.md).

## License

Licensed under either of [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE)
at your option. Copyright (c) Recursive AI, LLC. Third-party notices:
[THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md). OneNLP is unaffiliated
with other projects named OneNLP.
