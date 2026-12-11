# RecursiveAI.OneNlp

**Natural language processing in pure C# for .NET: tokenizers that match Hugging Face byte for byte, language identification, dates, money and units resolved to values, and tagging, parsing and entities: ten languages with small fast models, 84 with the large one.** spaCy-style analysis without Python, native code or model downloads: the models ship as NuGet packages, and everything is NativeAOT and trim clean. Targets .NET 10.

```sh
dotnet add package RecursiveAI.OneNlp
```

This core package needs no model:

```csharp
using RecursiveAI.OneNlp;
using RecursiveAI.OneNlp.Tokenizers;

string text = "The deal was signed in Paris on 5 March 2026 and cost $5m.";

Console.WriteLine(Nlp.DetectLanguage(text));                                            // en
foreach (Quantity q in Nlp.Quantities(text)) Console.WriteLine($"{q.Kind} {q.Value} {q.Currency}");   // Money 5000000 USD
DateRange? when = Nlp.ParseDate("the first Monday after Easter 2027", DateTimeOffset.Now);
Console.WriteLine($"{when?.Start:yyyy-MM-dd}");                                         // 2027-03-29

Tokenizer tokenizer = Tokenizer.FromFile("tokenizer.json");      // a Hugging Face tokenizer.json
Console.WriteLine(tokenizer.CountTokens("How long is this text, in tokens?"));
```

Tags, lemmas, parses and entities need a model package per language, such as [RecursiveAI.OneNlp.Models.English](https://www.nuget.org/packages/RecursiveAI.OneNlp.Models.English); add it and `Nlp.Analyze` and `Nlp.Entities` use it. Without one, they throw an exception that names the package to add.

Measured: language ID more accurate than Lingua and 7 to 28 times faster; recognizers F1 94–99 against Microsoft.Recognizers.Text's 45–60 in ten languages; tokenizers as fast or faster than Microsoft.ML.Tokenizers on every timed row.

- README: <https://github.com/recursive-ai-oss/onenlp-csharp#readme>
- Results, including the rows OneNLP loses: <https://github.com/recursive-ai-oss/onenlp-csharp/blob/main/docs/results-table.md>
- Changelog: <https://github.com/recursive-ai-oss/onenlp-csharp/blob/main/CHANGELOG.md>

Licensed `MIT OR Apache-2.0`. Copyright (c) Recursive AI, LLC. Unaffiliated with other projects named OneNLP.
