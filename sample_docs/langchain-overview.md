# LangChain Overview (sample document)

LangChain is a framework for building applications powered by large language models. It provides composable building blocks for prompts, chat models, document loaders, text splitters, embeddings, vector stores, retrievers, and output parsers, so developers can assemble an LLM application from tested parts instead of writing glue code from scratch.

The LangChain Expression Language, usually shortened to LCEL, composes these parts with a pipe operator. A typical chain pipes a prompt template into a chat model and then into an output parser, and LCEL gives that chain streaming, batching, and async support for free.

Document loaders read source material such as text files, Markdown, and PDFs into a common Document format with page content and metadata. Text splitters then break long documents into smaller chunks, because embedding models and LLM context windows both have size limits. RecursiveCharacterTextSplitter is the recommended general-purpose splitter because it tries paragraph breaks first, then line breaks, then sentences, then words.

LangChain is split into packages: langchain-core holds the base abstractions and LCEL, langchain-text-splitters holds the splitters, langchain-community holds third-party integrations such as document loaders, and provider packages like langchain-openai hold vendor-specific chat models and embeddings. Depending only on the packages you import keeps installs small.

A retriever is the component that fetches the most relevant chunks for a question. Vector stores can be exposed as retrievers, and because retrievers share one interface, application code does not change when the underlying store changes.
