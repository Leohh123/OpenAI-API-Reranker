# OpenAI-API-Reranker

## Overview

A lightweight FastAPI-based reranker model server compatible with the OpenAI API. Initially designed for platforms where frameworks like Xinference and LocalAI are challenging to deploy (e.g., NVIDIA Jetson), it seamlessly integrates with RAG frameworks such as [Dify](https://dify.ai/).

This project currently integrates the following models:
- [bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3)
- [jina-reranker-v3](https://huggingface.co/jinaai/jina-reranker-v3)
- [Qwen3-Reranker-0.6B](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B)

You can extend the server by adding your own models with minimal code.

## Dependencies

Install PyTorch, FastAPI, Transformers, and FlagEmbedding appropriate for your target platform. An `environment.yaml` file is provided for reference, tested on NVIDIA Jetson Orin NX (JetPack 6.2.1).

## Usage

### Model Availability Test

The `examples/` directory contains slightly modified official usage examples for each reranker model (adjusted to force GPU execution). Run these scripts to verify model functionality. For example, to test `jinaai/jina-reranker-v3`:

```
(rerank) nvidia@nvidia-desktop:~/openai-api-reranker$ cd examples/
(rerank) nvidia@nvidia-desktop:~/openai-api-reranker/examples$ python jina_reranker_v3.py
Score: 0.2988
Document: Green tea contains antioxidants called catechins that may help reduce inflammation and protect cells...
Score: 0.2250
Document: 绿茶富含儿茶素等抗氧化剂，可以降低心脏病风险，还有助于控制体重。...
Score: 0.1910
Document: Studies show that drinking green tea regularly can improve brain function and boost metabolism....
Score: 0.1624
Document: Le thé vert est riche en antioxydants et peut améliorer la fonction cérébrale....
Score: -0.1607
Document: El precio del café ha aumentado un 20% este año debido a problemas en la cadena de suministro....
Score: -0.1691
Document: Basketball is one of the most popular sports in the United States....
```

### Extending with Your Own Model

To add a custom model:
1. Create a file `my_reranker.py` in the `models/` directory.
2. Define a class `MyReranker` that inherits from the abstract base class `RerankerBase` (in `models/base.py`).
3. Implement the following two methods:
  - `__init__`: Initializes and loads the model.
  - `get_sorted_indexed_scores`: Accepts a query string `query` and a list of document strings `documents`. Returns a `list[tuple[int, float]]` where each tuple contains the document index and its relevance score, sorted in descending order of relevance.
4. Import `MyReranker` in `settings.py` and add it to the `all_models` dictionary, e.g., `{ "my-reranker": MyReranker, ... }`. Run `pytest` from the project root directory to verify that all integrated models pass the required tests.

### Running the Server

Activate the configured virtual environment and run `python server.py` to start the server with default settings.
- Use `--port PORT` to change the server port (default: 8914).
- Use `--verbose` to enable real-time logging of requests and responses for debugging.
- Use `--help` to view detailed usage information.

Visiting `http://localhost:8914` in your browser should display `OpenAI-API-Reranker is working!`, confirming successful startup.

The server implements the [Jina AI's v1 rerank API](https://jina.ai/reranker/). Test it using:

```bash
curl -X POST http://localhost:8914/v1/rerank \
  -H "Content-Type: application/json" \
  -d '{
    "model": "debug-reranker",
    "query": "What are the health benefits of green tea?",
    "top_n": 2,
    "documents": [
      "Green tea contains antioxidants called catechins that may help reduce inflammation and protect cells from damage.",
      "Studies show that drinking green tea regularly can improve brain function and boost metabolism.",
      "Basketball is one of the most popular sports in the United States."
    ],
    "return_documents": false
  }'
```

The `debug-reranker` model is for quick testing only, which outputs random relevance scores with a fixed seed, and is not based on a deep learning model. Replace the model name parameter to test other integrated models.

**Note:** The first time a Hugging Face Transformers-based reranker is used, an internet connection is required to download model files to the cache directory (e.g., `~/.cache/huggingface/hub/`). Alternatively, set the `HF_HOME` environment variable to a directory containing the model files. Once all models are cached locally, set `TRANSFORMERS_OFFLINE=1` to enable offline mode for faster startup or deployment in network-restricted environments.

### Integration with RAG Frameworks

For Dify:
1. Install the OpenAI-API-compatible plugin in Dify.
2. Click **Add Model**.
3. Select **Rerank** as the **Model Type**.
4. Fill in the **Authorization Name** (corresponding to a key in the `all_models` dictionary, e.g., `my-reranker`).
5. Set the **API endpoint URL** to `http://IP:8914/v1`, where `IP` is the rerank server's IP address.
6. Enter the **Model context size** based on the model you are using.
7. **Model display name**, **API Key**, and **model name for API endpoint** can be filled arbitrarily or left blank.
8. Click **Add**. The plugin will send a rerank request to validate functionality. If successful, the model configuration will be saved.

## FAQ

**Q1: ImportError on NVIDIA Jetson: `libcudss.so.0: cannot open shared object file: No such file or directory`**

Download and install the cuDSS version matching your system from [NVIDIA's website](https://developer.nvidia.com/cudss-downloads).

**Q2: `NaN` scores or `TypeError: scaled_dot_product_attention() got an unexpected keyword argument 'enable_gqa'` when running `examples/qwen3_reranker_06b.py`**

Your PyTorch version may be outdated. Download a newer PyTorch version compatible with your CUDA and JetPack release from [this index](https://pypi.jetson-ai-lab.io/).

## License

This project is licensed under the CC-BY-4.0 License.
