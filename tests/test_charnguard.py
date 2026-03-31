"""
tests/test_charnguard.py — Unit-тести для ChurnGuard (скорочена версія)
Покриває: data.py, model.py, modules/config.py
Запуск: python -m pytest tests/ -v
"""

import sys
import os
import pytest
import pandas as pd

# Додаємо корінь проєкту до шляху
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.data import generate
from modules.model import ChurnModel
from modules.config import load_config, _defaults


# ─────────────────────────
# DATA TESTS (4)
# ─────────────────────────

def test_generate_returns_dataframe():
    """generate() повертає DataFrame"""
    df = generate(n=100)
    assert isinstance(df, pd.DataFrame)


def test_generate_row_count():
    """Кількість рядків відповідає n"""
    df = generate(n=150)
    assert len(df) == 150


def test_generate_required_columns():
    """Датасет містить ключові колонки"""
    df = generate(n=50)
    required = ["CustomerID", "Термін (міс)", "Місячна оплата", "Відтік"]
    for col in required:
        assert col in df.columns


def test_generate_reproducible_with_seed():
    """Однаковий seed дає однакові дані"""
    df1 = generate(n=100, seed=42)
    df2 = generate(n=100, seed=42)
    assert df1.equals(df2)


# ─────────────────────────
# MODEL TESTS (4)
# ─────────────────────────

@pytest.fixture
def trained_model():
    df = generate(n=200, seed=42)
    model = ChurnModel(test_size=0.2, random_state=42)
    model.train(df)
    return model


def test_model_not_trained_initially():
    model = ChurnModel()
    assert not model.is_trained


def test_model_train_sets_trained(trained_model):
    assert trained_model.is_trained


def test_model_predict_range(trained_model):
    client = pd.DataFrame([{
        "Термін (міс)": 12,
        "Місячна оплата": 65.0,
        "Загальна оплата": 780.0,
        "Дзвінки підтримки": 2,
        "Тип договору": "Місяць-до-місяця",
        "Інтернет": "DSL",
        "Онлайн-захист": 0,
        "Пенсіонер": 0,
    }])
    prob = trained_model.predict(client)
    assert 0.0 <= prob <= 1.0


def test_predict_without_training_raises():
    model = ChurnModel()
    client = pd.DataFrame([{
        "Термін (міс)": 10,
        "Місячна оплата": 50,
        "Загальна оплата": 500,
        "Дзвінки підтримки": 1,
        "Тип договору": "Місяць-до-місяця",
        "Інтернет": "DSL",
        "Онлайн-захист": 0,
        "Пенсіонер": 0,
    }])
    with pytest.raises(RuntimeError):
        model.predict(client)


# ─────────────────────────
# CONFIG TESTS (2)
# ─────────────────────────

def test_defaults_structure():
    """_defaults() містить основні секції"""
    cfg = _defaults()
    assert "app" in cfg
    assert "paths" in cfg
    assert "model" in cfg


def test_load_config_invalid_returns_defaults(tmp_path):
    """Некоректний JSON → повертає defaults"""
    bad = tmp_path / "bad.json"
    bad.write_text("{invalid json", encoding="utf-8")
    cfg = load_config(str(bad))
    assert cfg == _defaults()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])