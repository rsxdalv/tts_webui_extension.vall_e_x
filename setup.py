import setuptools

setuptools.setup(
    name="tts_webui_extension.vall_e_x",
    packages=setuptools.find_namespace_packages(),
    version="0.1.0",
    author="rsxdalv",
    description="Vall-E-X: Multilingual text-to-speech model supporting English, Chinese, and Japanese",
    url="https://github.com/rsxdalv/tts_webui_extension.vall_e_x",
    project_urls={},
    scripts=[],
    install_requires=[
        "valle-x @ https://github.com/rsxdalv/VALL-E-X/releases/download/v0.0.1/valle_x-0.0.1-py3-none-any.whl",
    ],
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
)

