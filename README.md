\# 🍄 MyceliumCore: Inference-Time Plasticity Framework



\[!\[Version](https://img.shields.io/badge/version-2.0.0--beta-blueviolet)](https://github.com/your-repo/mycelium-core)

\[!\[License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

\[!\[Backend](https://img.shields.io/badge/backend-PyTorch%20%7C%20JAX-orange)](src/mycelium\_core/core)

\[!\[Complexity](https://img.shields.io/badge/complexity-O(N%20log%20N)-blue)](src/mycelium\_core/topology)



\*\*MyceliumCore\*\* é um framework de Machine Learning de próxima geração baseado na pesquisa \*"Mycelium AI: Inference-Time Plasticity in Decentralized Neural Architectures"\*. 



Diferente de arquiteturas estáticas (Transformers/CNNs), o MyceliumCore introduz a \*\*Plasticidade Durante a Inferência\*\*, permitindo que os pesos do modelo se adaptem localmente a novas informações e curem "lesões estruturais" em tempo real, sem a necessidade de computação de gradiente global (Backprop) durante o uso.



\---



\## 🧬 Visão Geral da Arquitetura



O framework abandona o paradigma de matrizes de atenção globais rígidas em favor de um \*\*Grafo Small-World\*\* inspirado em redes miceliais fúngicas.



\### Conceitos Chave:

\*   \*\*Dualidade Pedra-Areia (Stone-Sand)\*\*: 

&#x20;   \*   \*\*Pedra ($W\_{stone}$)\*\*: Parâmetros estruturais treinados globalmente e fixos na inferência.

&#x20;   \*   \*\*Areia ($W\_{sand}$)\*\*: Memória volátil local que evolui a cada passo de denoising via regra Hebbiana.

\*   \*\*Mecanismo Meta-Nervo ($g\_i$)\*\*: Um gate homeostático que mede a incerteza semântica local e regula a taxa de plasticidade.

\*   \*\*Difusão Micelial\*\*: Implementação descentralizada de DDPM (Denoising Diffusion Probabilistic Models) sobre topologias de grafos.



\---



\## 🛠️ Estrutura do Projeto



```text

mycelium\_project/

├── src/mycelium\_core/

│   ├── core/         # Engine de Tensores agnóstica (PyTorch/JAX)

│   ├── layers/       # Blocos Miceliais (Equações de Plasticidade)

│   ├── topology/     # Grafos Small-World e Matrizes Normalizadas

│   ├── diffusion/    # Algoritmo de Difusão Descentralizada

│   └── resilience/   # Simuladores de Lesão e Autocura

└── main.py           # Pipeline de demonstração industrial

```



\---



\## 🚀 Instalação e Requisitos



\*   \*\*Python\*\*: 3.10+

\*   \*\*Backends Suportados\*\*: PyTorch 2.0+ (CUDA/MPS), JAX (em breve).



```bash

\# Clone o repositório

git clone https://github.com/seu-usuario/mycelium-core.git

cd mycelium-core



\# Instale as dependências

pip install torch numpy

```



\---



\## 💻 Exemplo de Uso Rápido



O MyceliumCore foi projetado para ser intuitivo, apesar da sua complexidade matemática interna.



```python

from mycelium\_core.diffusion.mycelium\_ddpm import MyceliumModel

import torch



\# 1. Instanciar o Modelo (1024 nodos, 128 dim latente)

model = MyceliumModel(num\_nodes=1024, d\_model=128, d\_cond=64)



\# 2. Inicializar a Memória Areia (Tabula Rasa)

model.reset\_all\_sand(batch\_size=1, device="cuda")



\# 3. Realizar Inferência Plástica (Forward Pass)

\# h\_next é gerado enquanto W\_sand se adapta ao contexto local

h\_next = model(x\_t, t, context, is\_inference=True)

```



\---



\## 🛡️ Resiliência e Autocura (Self-Healing)



Uma das maiores inovações do MyceliumCore é a sua capacidade de sobreviver a falhas catastróficas. No módulo `resilience`, implementamos o conceito de \*\*Lesão Estrutural\*\*.



\*   \*\*Detecção\*\*: O Meta-Nervo detecta quando um nodo recebe informações incoerentes dos vizinhos ($g\_i \\to 1$).

\*   \*\*Resposta\*\*: A plasticidade de resgate acelera a atualização da Areia naquela região específica.

\*   \*\*Resultado\*\*: O modelo reconstrói o sinal original mesmo se 30% da rede for desativada no meio da inferência.



\---



\## 📊 Especificações Técnicas (Tabela de Engenharia)



| Dimensão | Especificação |

| :--- | :--- |

| \*\*Complexidade Algorítmica\*\* | $O(N \\log N)$ para propagação de mensagens. |

| \*\*Estabilidade\*\* | Garantida via Matriz de Adjacência Normalizada ($\\tilde{A}\_{ij}$). |

| \*\*Convergência\*\* | Provada via Teorema do Ponto Fixo de Banach (Teorema 5.2). |

| \*\*Limite de Memória\*\* | Norma infinita do $W\_{sand}$ limitada por $\\frac{\\eta\\delta}{1-\\gamma}$ (Teorema 5.1). |

| \*\*Hardware\*\* | Otimizado para NVIDIA CUDA e Apple Silicon (MPS). |



\---



\## 📜 Citação



Se você utiliza o MyceliumCore em sua pesquisa, por favor cite o trabalho original:



```bibtex

@article{alves2026mycelium,

&#x20; title={Mycelium AI: Inference-Time Plasticity in Decentralized Neural Architectures},

&#x20; author={Alves, Cássio Rodrigues},

&#x20; year={2026},

&#x20; journal={Brasil Neural Research}

}

```



\---



\## ⚖️ Licença



Distribuído sob a licença MIT. Veja `LICENSE` para mais informações.



\---

\*"O Mycelium AI não é apenas sobre como a informação flui, mas sobre como os parâmetros evoluem."\*

