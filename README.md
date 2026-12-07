# Creatit

Creatit helps turn questions into source-based reports and complex ideas into clear diagrams. Search and review web sources before building a downloadable research report, or describe a system or process to create an editable diagram.

## Requirements

- Python 3.11 or newer
- `uv`
- Node.js and npm
- A Hugging Face Inference Providers token with inference access and available credits

## Configure

Copy `.env.example` to `.env` in the project root and fill in your credentials:

```powershell
Copy-Item .env.example .env
```

Use a model and provider currently available to your Hugging Face account. Keep `.env` private; never commit or share the token.

Creatit currently uses Hugging Face's OpenAI-compatible inference API for its language models. The integration uses an OpenAI-compatible client, so it can be adapted to another compatible LLM provider. However, the endpoint and Hugging Face token settings are currently fixed in the code: using a different provider requires changing the endpoint, credentials, and model configuration. An arbitrary API key alone will not work, and provider-specific features may need additional changes.

Install the frontend dependencies from the project root:

```powershell
npm --prefix frontend ci
```

## Run the App

Open two PowerShell terminals in the project root.

In terminal 1, start the Python API. **This terminal shows backend logs**, including model, web search, page extraction, and report errors:

```powershell
uv run --native-tls uvicorn web_api:app --host 127.0.0.1 --port 8000 --reload
```

In terminal 2, start the React frontend. **This terminal shows Vite and frontend logs**:

```powershell
npm --prefix frontend run dev -- --host 127.0.0.1
```

Open [http://127.0.0.1:5173](http://127.0.0.1:5173). The frontend proxies `/api` requests to the Python service on port `8000`. Keep both terminals running while using the app.

Use the sun/moon control in the top bar to switch between light and dark themes. Creatit remembers the selected theme in the browser.

## Research Workflow

1. Enter a research topic and start a search.
2. Review the search results and select the sources to keep. Each decision is saved as relevance feedback.
3. Create a report. The first five selected sources, in the order shown, are used. Their pages are fetched when possible; search snippets are used as fallback.
4. Download the report as `.docx` or `.pdf`. Files are saved under `reports/`.

If the generated search queries return no results, Creatit retries using the original question and an alternative search backend. Search providers can still be temporarily unavailable; try again or rephrase the question if no sources are found.

Reports aim for 1,000–1,400 words and cite the sources used. Actual length depends on the evidence available, how many approved pages can be read, and the output limits of the configured model. AI-generated reports can contain errors, so check the original sources and verify important claims.

Reports render Markdown headings, emphasis, links, and lists in the browser and in the Word and PDF downloads. Word documents remain editable; newly generated downloads use the updated formatting.

The ranker uses TF-IDF until the feedback data has at least four relevant and four irrelevant examples. It then uses a logistic-regression classifier trained from `feedback/relevance.csv`.

## Diagram Studio

Choose **Diagram studio**, describe the system or process, select **Architecture** or **Flowchart**, and create a preview. Use **Download diagram** to save the editable `.drawio` file, then open it in [diagrams.net](https://app.diagrams.net/) to review and edit it.

For AWS designs, mention AWS services, VPCs, subnets, or availability zones in the description. The generator adds AWS service stencils and nests resources inside the requested network boundaries.

Diagram generation uses the same `HF_MODEL` and Hugging Face key as research reports. Inference-provider usage may consume account credits.

## Useful Commands

Evaluate the rankers offline:

```powershell
uv run --native-tls python research.py --evaluate
```

Check and build the frontend:

```powershell
npm --prefix frontend run lint
npm --prefix frontend run build
```

Run the research CLI without the interactive source-review step:

```powershell
uv run --native-tls python research.py --no-review "your research topic"
```

## Output and Data

- Reports go to `reports/` by default. Set `REPORT_DIR` to change the output directory.
- Relevance labels go to `feedback/relevance.csv` by default. Set `RELEVANCE_DATA` to change the data file.
- Research run state is held in memory by the API process. Restarting Uvicorn clears active runs; saved reports and feedback remain on disk.
- The default report and feedback directories are ignored by Git because they may contain private research data. If you configure different directories, keep those paths out of version control too.

## Project Origins

This project was developed in a checkout of [emarco177/langchain-course](https://github.com/emarco177/langchain-course). Check the upstream project's license and retain any applicable notices before redistributing inherited code.
