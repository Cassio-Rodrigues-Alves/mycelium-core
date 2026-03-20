"""
Mycelium Diffusion Module.
Implementa o Denoising Diffusion Probabilistic Model (DDPM) 
reimaginado para operar de forma descentralizada sobre o grafo fúngico.
"""

import math
import torch
import torch.nn as nn
from typing import Tuple, Optional

# Nossas construções anteriores
from mycelium_core.core.engine import engine
from mycelium_core.topology.graph import MyceliumTopology
from mycelium_core.layers.mycelium_block import MyceliumConsciousness, MyceliumBlock

class MyceliumDiffusionScheduler:
    """
    Controlador do fluxo de ruído (Forward) e denoising (Reverse).
    Baseado em um schedule linear de variâncias (\beta_t).
    """
    def __init__(self, num_timesteps: int = 1000, beta_start: float = 1e-4, beta_end: float = 0.02, device: torch.device = torch.device('cpu')):
        self.num_timesteps = num_timesteps
        self.device = device
        
        # Define a taxa de adição de ruído (Schedule Linear padrão de DDPM)
        self.betas = torch.linspace(beta_start, beta_end, num_timesteps, device=device)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        
        # Para o passo reverso (t -> t-1)
        self.alphas_cumprod_prev = torch.cat([torch.tensor([1.0], device=device), self.alphas_cumprod[:-1]])
        self.posterior_variance = self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)

    def add_noise(self, x_0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """Processo Forward (Treinamento): Adiciona ruído a imagem/sinal original."""
        # Extrai \sqrt{\bar{\alpha}_t} e \sqrt{1 - \bar{\alpha}_t} para o batch
        sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod[t])[:, None, None]
        sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod[t])[:, None, None]
        
        # q(x_t | x_0) = \sqrt{\bar{\alpha}_t} x_0 + \sqrt{1 - \bar{\alpha}_t} \epsilon
        return sqrt_alphas_cumprod * x_0 + sqrt_one_minus_alphas_cumprod * noise


class MyceliumModel(nn.Module):
    """
    O Modelo Generativo Completo do Mycelium AI.
    Substitui a arquitetura U-Net estática por um grafo dinâmico e plástico.
    """
    def __init__(
        self, 
        num_nodes: int, 
        d_model: int, 
        d_cond: int, 
        num_layers: int = 4, 
        k_degree: int = 6, 
        p_shortcut: float = 0.1
    ):
        super().__init__()
        self.num_nodes = num_nodes
        self.d_model = d_model
        
        # 1. Gerenciamento do Grafo (Fase 2)
        self.topology = MyceliumTopology(num_nodes=num_nodes, k_degree=k_degree, p_shortcut=p_shortcut)
        
        # 2. Consciência do Nodo (Fase 3 - \phi_in, P_i, \tau(t), \psi(c))
        # Presumimos que \phi_in (projeção linear de entrada) seja mapeado para d_model
        self.phi_in = nn.Linear(d_model, d_model)
        self.consciousness = MyceliumConsciousness(num_nodes=num_nodes, d_model=d_model, d_cond=d_cond)
        
        # 3. Empilhamento dos Blocos Plásticos (Fase 4 - W_stone, W_sand, Meta-Nerve)
        self.layers = nn.ModuleList([
            MyceliumBlock(num_nodes=num_nodes, d_model=d_model) for _ in range(num_layers)
        ])
        
        # 4. Projeção de Saída (Estimador de Ruído \hat{\epsilon})
        self.norm_out = nn.LayerNorm(d_model)
        self.proj_out = nn.Linear(d_model, d_model)
        
        # O estado do grafo será cacheado na primeira passagem
        self.A_norm: Optional[torch.Tensor] = None

    def reset_all_sand(self, batch_size: int, device: torch.device):
        """Limpa a memória de todos os blocos no início de uma nova geração (Inference-Time)."""
        for layer in self.layers:
            layer.reset_sand(batch_size, device)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, c: torch.Tensor, is_inference: bool = True) -> torch.Tensor:
        """
        Passo do modelo estimador de ruído: \hat{\epsilon}_\theta(x_t, t, c, \tilde{A}).
        x_t: [Batch, N, d_model] - O estado caótico/ruidoso atual.
        t: [Batch] - Timesteps atuais.
        c: [Batch, d_cond] - Intenção (Prompt textual/Classe).
        """
        device = x_t.device
        
        # Se a topologia não foi gerada no device correto, gera (Custo O(1) de setup)
        if self.A_norm is None or self.A_norm.device != device:
            self.A_norm = self.topology.build_topology(device=device)

        # 1. Projeção inicial \phi_in e Geração da Consciência (h_0)
        x_proj = self.phi_in(x_t)
        h = self.consciousness(x_proj, t, c)
        
        # 2. Propagação pelo Grafo Fúngico (Empilhamento Profundo com Plasticidade)
        for layer in self.layers:
            # O estado h_l entra na camada, os pesos Areia (W_sand) de CADA NODO
            # se atualizam dinamicamente com base no Meta-Nervo, e sai h_{l+1}.
            h = layer(h, self.A_norm, is_inference=is_inference)
            
        # 3. Projeção final para prever o ruído presente no mosaico
        h = self.norm_out(h)
        noise_pred = self.proj_out(h)
        
        return noise_pred