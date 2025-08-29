from setuptools import setup, find_packages

setup(
	name="shroom_guard",
	version="0.1.0",
	description="Model-agnostic hallucination detection (SHROOM-Guard)",
	packages=find_packages(exclude=("tests",)),
	python_requires=">=3.10",
	install_requires=[
		"torch>=2.2.0",
		"transformers>=4.41.0",
		"datasets>=2.19.0",
		"accelerate>=0.30.0",
		"scikit-learn>=1.4.0",
		"numpy>=1.26.0",
		"pandas>=2.2.0",
		"tqdm>=4.66.0",
		"rich>=13.7.0",
		"python-dotenv>=1.0.1",
		"sentencepiece>=0.2.0",
		"protobuf>=4.25.0",
	],
) 