import os
from setuptools import setup, find_packages


# read the contents of your README file
this_directory = os.path.abspath(os.path.dirname(__file__))
with open(os.path.join(this_directory, 'README.md'), encoding='utf-8') as f:
    long_description = f.read()


requirements = [
    # pin RLlib since its API changes a lot between versions
    'ray[rllib]==2.61.0',
    # required by RLlib; it doesn't support TensorFlow anymore
    'torch>=2.4.0',
    # for viewing training progress
    'tensorboard>=2.17.0',
    'gymnasium>=1.0.0',
    'structlog>=24.1.0',
    'structlog-round>=1.0',
    'shapely>=2.0.0',
    # also installs pillow, which is used for saving gifs
    'matplotlib>=3.9.0',
    'numpy>=2.0.0',
    'pandas>=2.2.2',
    'tqdm>=4.66.0',
    'joblib>=1.4.0',
    'svgpath2mpl>=1.0.0',
]

eval_requirements = [
    'jupyter>=1.0.0',
    'seaborn>=0.13.2',
]

test_requirements = [
    'flake8',
    'pytest',
]

setup(
    name='deepcomp',
    version='1.4.2',
    author='Stefan Schneider',
    description="DeepCoMP: Self-Learning Dynamic Multi-Cell Selection for Coordinated Multipoint (CoMP)",
    long_description=long_description,
    long_description_content_type='text/markdown',
    url='https://github.com/CN-UPB/DeepCoMP',
    packages=find_packages(exclude=['tests']),
    python_requires=">=3.11",
    install_requires=requirements + eval_requirements,
    extras_require={'test': test_requirements},
    zip_safe=False,
    entry_points={
        'console_scripts': [
            'deepcomp=deepcomp.main:main'
        ]
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
)
