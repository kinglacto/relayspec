---
language:
- pt
license: cc-by-4.0
task_categories:
- question-answering
- text-generation
tags:
- agronegocio
- fine-tuning
- sintetico
size_categories:
- n<1K
---

# CampoVivo-Knowledge-Base

645 exemplos em formato de conversa (`messages` com papéis `system`, `user`
e `assistant`) sobre a **CampoVivo Agrotech**, empresa fictícia criada para o
trabalho de Fine-Tuning. Arquivo: `campovivo_knowledge_base.jsonl` (JSON Lines).

Conteúdo: produtos, recursos, planos e preços, suporte, segurança e LGPD,
hardware, objeções de clientes, cenários de uso, glossário e perguntas fora de
escopo. A base foi gerada de forma programática a partir de uma base de fatos
única, com apoio de LLM na redação, e uma amostra de 10% foi separada para revisão manual de consistência.

```python
from datasets import load_dataset
ds = load_dataset("json", data_files="campovivo_knowledge_base.jsonl", split="train")
```
