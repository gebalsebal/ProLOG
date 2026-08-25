#!/bin/bash
# ESMFold 환경 구축 자동화 스크립트 (C++ 빌드 우회 적용)
# chmod +x setup_esmfold.sh
# ./setup_esmfold.sh

# 1. Conda 가상환경 생성 및 활성화
eval "$(conda shell.bash hook)"
conda create -n esmfold python=3.9 -y
conda activate esmfold

# 2. PyTorch 컴파일 완료 버전(Wheel) 고정 설치
pip install torch==1.12.1+cu113 --extra-index-url https://download.pytorch.org/whl/cu113

# 3. 필수 유틸리티 설치
pip install "dllogger @ git+https://github.com/NVIDIA/dllogger.git"

# 4. OpenFold 다운로드 및 C++ 컴파일 무력화 (핵심)
rm -rf openfold # 기존 폴더가 있다면 삭제
git clone https://github.com/aqlaboratory/openfold.git
cd openfold
git checkout 4b41059694619831a7db195b7e0988fc4ff3a307

# setup.py 덮어쓰기를 통한 빌드 우회
cat << 'EOF' > setup.py
from setuptools import setup, find_packages
setup(name='openfold', version='1.0.0', packages=find_packages())
EOF

pip install -e .
cd ..

# 5. ESMFold 최종 설치
pip install "fair-esm[esmfold]"
echo "ESMFold 환경 구축이 성공적으로 완료되었습니다."