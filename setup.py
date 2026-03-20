from setuptools import setup, find_packages

# Lê o README para a descrição longa do PyPI/Pacote
with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="mycelium-core",
    version="2.0.0b1",
    author="Cássio Rodrigues Alves",
    author_email="contato@mycelium.ai", # Placeholder para contato de pesquisa
    description="Inference-Time Plasticity in Decentralized Neural Architectures",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/seu-usuario/mycelium-core", # URL do repositório
    project_urls={
        "Bug Tracker": "https://github.com/seu-usuario/mycelium-core/issues",
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Intended Audience :: Science/Research",
    ],
    
    # Define onde o código fonte está localizado
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    
    # Dependências mínimas para o funcionamento do Core
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.0.0",
        "numpy>=1.24.0",
        "typing_extensions>=4.5.0",
    ],
    
    # Extras (Opcionais: pip install mycelium-core[dev])
    extras_require={
        "dev": [
            "pytest>=7.3.0",
            "matplotlib>=3.7.0",
            "tqdm>=4.65.0",
        ],
    },

    # Permite rodar o exemplo de inferência via CLI após instalar
    entry_points={
        "console_scripts": [
            "mycelium-demo=main:run_mycelium_inference",
        ],
    },
    
    include_package_data=True,
    zip_safe=False,
)