"""
Mycelium Core Tensor Engine.
Fornece abstração agnóstica de backend (PyTorch, JAX) com foco em
vetorização rigorosa (einsum) e execução livre de gradientes globais.
"""

import abc
import contextlib
from typing import Any, Union, Tuple, Optional

# Tipagem estrita para flexibilidade de backend
TensorType = Any  # Pode ser torch.Tensor, jnp.ndarray ou np.ndarray


class TensorEngine(abc.ABC):
    """
    Classe base abstrata (Interface) para o motor de tensores.
    Garante que todas as operações matemáticas do Mycelium AI sejam
    vetorizadas e compatíveis com múltiplos aceleradores de hardware.
    """

    @property
    @abc.abstractmethod
    def name(self) -> str:
        pass

    @abc.abstractmethod
    def set_device(self, device_hint: Optional[str] = None) -> Any:
        """Configura e retorna o dispositivo (CPU, CUDA, MPS, TPU)."""
        pass

    @abc.abstractmethod
    def no_grad(self) -> contextlib.AbstractContextManager:
        """
        Gerenciador de contexto obrigatório para Inference-Time Plasticity.
        Bloqueia a computação do gradiente global da perda.
        """
        pass

    @abc.abstractmethod
    def einsum(self, equation: str, *operands: TensorType) -> TensorType:
        """Multiplicação tensorial otimizada (proibição de loops Python)."""
        pass

    @abc.abstractmethod
    def clip(self, tensor: TensorType, min_val: float, max_val: float) -> TensorType:
        """Clipping essencial para o Teorema 5.1 (Memória Areia Limitada)."""
        pass

    @abc.abstractmethod
    def sigmoid(self, tensor: TensorType) -> TensorType:
        """Ativação Sigmoide (usada no mecanismo Meta-Nervo)."""
        pass

    @abc.abstractmethod
    def gelu(self, tensor: TensorType) -> TensorType:
        """Ativação GELU (usada na Mensagem Biológica)."""
        pass

    @abc.abstractmethod
    def abs_diff_sum(self, t1: TensorType, t2: TensorType, dim: int = -1) -> TensorType:
        """Calcula a soma da diferença absoluta: sum(|t1 - t2|). Base do Meta-Nervo."""
        pass


class TorchEngine(TensorEngine):
    """
    Implementação robusta em PyTorch otimizada para escalabilidade.
    Suporta kernels nativos e roteamento dinâmico de hardware.
    """

    def __init__(self):
        import torch
        import torch.nn.functional as F
        self.torch = torch
        self.F = F
        self.device = self.set_device()

    @property
    def name(self) -> str:
        return "PyTorch_Core"

    def set_device(self, device_hint: Optional[str] = None) -> Any:
        if device_hint:
            device = self.torch.device(device_hint)
        elif self.torch.cuda.is_available():
            device = self.torch.device("cuda")
        elif self.torch.backends.mps.is_available():
            device = self.torch.device("mps")  # Apple Silicon M1/M2/M3
        else:
            device = self.torch.device("cpu")
        return device

    def no_grad(self) -> contextlib.AbstractContextManager:
        return self.torch.no_grad()

    def einsum(self, equation: str, *operands: TensorType) -> TensorType:
        return self.torch.einsum(equation, *operands)

    def clip(self, tensor: TensorType, min_val: float, max_val: float) -> TensorType:
        return self.torch.clamp(tensor, min=min_val, max=max_val)

    def sigmoid(self, tensor: TensorType) -> TensorType:
        return self.torch.sigmoid(tensor)

    def gelu(self, tensor: TensorType) -> TensorType:
        return self.F.gelu(tensor)

    def abs_diff_sum(self, t1: TensorType, t2: TensorType, dim: int = -1) -> TensorType:
        return self.torch.sum(self.torch.abs(t1 - t2), dim=dim)


class BackendRegistry:
    """
    Fábrica responsável por instanciar a engine correta.
    Permite transição fluida para JAX no futuro sem reescrever o código de alto nível.
    """
    _engine: Optional[TensorEngine] = None

    @classmethod
    def get_engine(cls, backend_name: str = "pytorch") -> TensorEngine:
        if cls._engine is not None:
            return cls._engine

        if backend_name.lower() == "pytorch":
            cls._engine = TorchEngine()
        elif backend_name.lower() == "jax":
            raise NotImplementedError("JAX Engine stubbed for v2.0.")
        else:
            raise ValueError(f"Backend '{backend_name}' não suportado.")
        
        return cls._engine

# Singleton global para uso nos módulos subsequentes
engine = BackendRegistry.get_engine("pytorch")