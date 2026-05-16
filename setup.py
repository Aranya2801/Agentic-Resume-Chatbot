"""Agentic Resume Chatbot — Package Setup"""
from setuptools import setup, find_packages
setup(
    name="agentic-resume-chatbot",
    version="2.0.0",
    author="Aranya2801",
    description="Production-grade LangGraph agent for intelligent resume Q&A",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    url="https://github.com/Aranya2801/Agentic-Resume-Chatbot",
    packages=find_packages(exclude=["tests*", "notebooks*", "scripts*"]),
    python_requires=">=3.11",
    install_requires=open("requirements.txt").read().splitlines(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Programming Language :: Python :: 3.11",
        "License :: OSI Approved :: MIT License",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    entry_points={"console_scripts": [
        "resume-chat=src.ui.streamlit_app:main",
        "resume-api=src.api.main:app",
        "resume-ingest=scripts.ingest_resume:main",
    ]},
)
