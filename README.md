# AgriGPT - Agricultural AI Agent

AgriGPT is a scalable, production-ready AI agent built with **FastAPI**, **LangGraph**, and **Google Gemini 2.5 Flash**. It acts as an intelligent agricultural assistant capable of diagnosing crop pests and retrieving information on government agricultural schemes.

## Features

- **Dynamic API Key Handling:** Users can securely submit their own Google Gemini API key via the request payload.
- **LangGraph Agent:** Intelligent routing that forces the LLM to use specific tools before answering.
- **Custom Tools:** \* `pests`: Diagnoses crop diseases and suggests treatments (e.g., Rice, Wheat, Tomato).
  - `schemes`: Retrieves eligibility and benefits for government agricultural schemes.
- **LangSmith Observability:** Full tracing enabled for debugging agent and tool calls.
- **Production Logging:** System events and errors are recorded to a local log file.

## Prerequisites

- Python 3.9+
- A Google Gemini API Key
- (Optional) A LangSmith API Key for observability

## Setup Instructions

**1. Install Dependencies**

```bash
pip install -r requirements.txt
```
