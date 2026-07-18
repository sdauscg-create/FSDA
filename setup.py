from setuptools import find_packages, setup


setup(
    name='fsda',
    version='1.0.0',
    description=(
        'Frequency-guided self-training for cross-domain coastal wetland '
        'mapping'),
    packages=find_packages(),
    python_requires='>=3.8,<3.9',
)
