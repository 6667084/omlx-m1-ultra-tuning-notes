# Restoring the oMLX stack on a new Mac · 在新 Mac 上还原 oMLX 配置

Files · 文件
- `settings.redacted.json` — global oMLX `~/.omlx/settings.json` with secrets removed. Replace `<DIR>`, set your own API key in the admin UI, add a proxy only if you need one. 全局设置（已脱敏）。
- `model_settings.json` — per-model settings for the 5 models (aliases, context, max tokens, sampling, MTP, TTL, pinning). Key = model **directory name**. 五个模型的逐模型设置，键名=模型目录名。

Order · 顺序
1. Install oMLX (we run 0.7.0 build 2987). Start it once, then **quit** so it does not overwrite files. 安装并先启动一次再退出。
2. Download the models (see the three model repos; for embedding/reranker use the upstream repos below) into `<DIR>/production-models` (symlinks are fine). 下载模型。
   - `mlx-community/Qwen3-Embedding-0.6B-8bit` (rev 407ad23…)
   - `BAAI/bge-reranker-v2-m3` (rev 953dc6f…)
3. Copy the two JSON files into `~/.omlx/` (chmod 600), fix `<DIR>` and the key fields, start oMLX. 拷入、改路径与密钥、启动。
4. Check: `GET /v1/models/status` lists 5 models; `~/.omlx/logs` has no crash; run a 3-prompt chat decode, 1K/4K/16K prefill, and a short vision test. 验证。
5. Create one sub-key per client and give each its own env var; never export the master key to agents. 每个客户端一个 sub-key。

Do not · 不要
- Re-use stale `mtp_num_draft_tokens` (ignored by 0.7.0); leave MTP depth empty for the MoE model and `mtp_fixed_depth: 2` for the 27B.
- Turn on hot cache on a 64 GB Mac; set `model_type_override=llm` on vision-capable models; point another engine at the production folder.

---

## Update 2026-12-29 · oMLX 0.8.9 stack (`config/2026-12-29/`)

The original `settings.redacted.json` and `model_settings.json` above remain unchanged for **historical `oMLX 0.7.0` reproducibility**. For the current **4-model `oMLX 0.8.9` (build `4515`)** stack, `config/2026-12-29/` provides **two per-model merge snippets only** (not a full `~/.omlx/model_settings.json` replacement):

1. `config/2026-12-29/qwen4-model-entry.json` → `YCF-AI/Qwen4-35B-A3B-Swift-Heretic-MLFix-oQ4e-MTP-FP16-MLX` (`7f435f5914bb9e8db6096f4cb490658f653e34af`)
   - Uses `reasoning_effort: "xhigh"` (pass `reasoning_effort="off"` per request to disable thinking), `max_context_window: 196608`, adaptive MTP (`mtp_enabled: true`).
   - **Important when merging over an older entry:** remove any stale `mtp_fixed_depth` key so Qwen4 does not inherit a fixed depth from an earlier model.
2. `config/2026-12-29/muse-model-entry.json` → `YCF-AI/Muse-Glimmer-1.5-30B-heretic-v2-oQ4e-FP16-MLX` (`92c78b98a8d513c5c1f75346d6e9d9dcb4799223`) + companion drafter `YCF-AI/Muse-Glimmer-1.5-30B-DFlash2-MLX-4bit-FP16` (`9c83704835843c42d5d127b05bc1276aeccf4a09`)
   - Uses `reasoning_effort: "high"`, `max_context_window: 262144`, `dflash_block_size: 8`, `dflash_verify_mode: "adaptive"`, `dflash_draft_quant_enabled: false`, `guided_grammar_enabled: false` (workaround for `#6739` / `#7240`), `trust_remote_code: false`.
   - **Path placeholder:** replace the **entire** `<path-to>/Muse-Glimmer-1.5-30B-DFlash2-MLX-4bit` value with the absolute path to your downloaded drafter directory. Note that the local directory name omits the `-FP16` suffix used by the Hugging Face repo ID.
3. **Two BGE models are still required for the complete 4-model stack** (`oMLX >= 0.7.1`, after `#4168` fixed the XLM-R FP16 mask cast):
   - `YCF-AI/bge-m3-fp16-MLX` (`35c1c314c7b73409d7e839ee810a4b43bafd060b`, 391 FP16 tensors)
   - `YCF-AI/bge-reranker-v2-m3-fp16-MLX` (`2fc0f601e5d26f823889fd4d52877c03ca74f58e`, 393 FP16 tensors)
   - The superseded `bge-m3-8bit-MLX` and `bge-reranker-v2-m3-fp16emb` repos were set private on 2026-12-13 (HTTP 401 anonymously).
4. Keep visual-structure guidance prompts (e.g., `S-guide`) in client-side dedicated drawing/HTML chats only — do not put them into shared oMLX server defaults.
