"""Пищевая ценность сырых фруктов по USDA FoodData Central, SR Legacy."""

from decimal import Decimal, ROUND_HALF_UP

from .errors import AppError

CATALOG_VERSION = "usda-sr-legacy-2018-v2"
SOURCE_NAME = "USDA FoodData Central / SR Legacy"
SOURCE_URL = "https://fdc.nal.usda.gov/download-datasets/"
MAX_MASS_G = 100_000
FOODS = {
	"apple": {"fdc_id": 171688, "description": "Apples, raw, with skin", "kcal_per_100g": 52},
	"banana": {"fdc_id": 173944, "description": "Bananas, raw", "kcal_per_100g": 89},
	"pear": {"fdc_id": 169118, "description": "Pears, raw", "kcal_per_100g": 57},
	"orange": {
		"fdc_id": 169097,
		"description": "Oranges, raw, all commercial varieties",
		"kcal_per_100g": 47,
	},
}

NUTRIENT_DEFINITIONS = {
	"protein_g": {"label": "Белки", "unit": "г", "group": "macros"},
	"fat_g": {"label": "Жиры", "unit": "г", "group": "macros"},
	"carbohydrate_g": {"label": "Углеводы", "unit": "г", "group": "macros"},
	"fiber_g": {"label": "Клетчатка", "unit": "г", "group": "macros"},
	"vitamin_c_mg": {"label": "Витамин C", "unit": "мг", "group": "vitamins"},
	"vitamin_a_rae_ug": {"label": "Витамин A", "unit": "мкг RAE", "group": "vitamins"},
	"vitamin_b1_mg": {"label": "Витамин B1 (тиамин)", "unit": "мг", "group": "vitamins"},
	"vitamin_b2_mg": {"label": "Витамин B2 (рибофлавин)", "unit": "мг", "group": "vitamins"},
	"vitamin_b3_mg": {"label": "Витамин B3 (ниацин)", "unit": "мг", "group": "vitamins"},
	"vitamin_b6_mg": {"label": "Витамин B6", "unit": "мг", "group": "vitamins"},
	"folate_ug": {"label": "Витамин B9 (фолаты)", "unit": "мкг", "group": "vitamins"},
	"vitamin_e_mg": {"label": "Витамин E", "unit": "мг", "group": "vitamins"},
	"vitamin_k_ug": {"label": "Витамин K", "unit": "мкг", "group": "vitamins"},
}
NUTRIENTS_PER_100G = {
	"apple": {
		"protein_g": 0.26,
		"fat_g": 0.17,
		"carbohydrate_g": 13.81,
		"fiber_g": 2.4,
		"vitamin_c_mg": 4.6,
		"vitamin_a_rae_ug": 3,
		"vitamin_b1_mg": 0.017,
		"vitamin_b2_mg": 0.026,
		"vitamin_b3_mg": 0.091,
		"vitamin_b6_mg": 0.041,
		"folate_ug": 3,
		"vitamin_e_mg": 0.18,
		"vitamin_k_ug": 2.2,
	},
	"banana": {
		"protein_g": 1.09,
		"fat_g": 0.33,
		"carbohydrate_g": 22.84,
		"fiber_g": 2.6,
		"vitamin_c_mg": 8.7,
		"vitamin_a_rae_ug": 3,
		"vitamin_b1_mg": 0.031,
		"vitamin_b2_mg": 0.073,
		"vitamin_b3_mg": 0.665,
		"vitamin_b6_mg": 0.367,
		"folate_ug": 20,
		"vitamin_e_mg": 0.1,
		"vitamin_k_ug": 0.5,
	},
	"pear": {
		"protein_g": 0.36,
		"fat_g": 0.14,
		"carbohydrate_g": 15.23,
		"fiber_g": 3.1,
		"vitamin_c_mg": 4.3,
		"vitamin_a_rae_ug": 1,
		"vitamin_b1_mg": 0.012,
		"vitamin_b2_mg": 0.026,
		"vitamin_b3_mg": 0.161,
		"vitamin_b6_mg": 0.029,
		"folate_ug": 7,
		"vitamin_e_mg": 0.12,
		"vitamin_k_ug": 4.4,
	},
	"orange": {
		"protein_g": 0.94,
		"fat_g": 0.12,
		"carbohydrate_g": 11.75,
		"fiber_g": 2.4,
		"vitamin_c_mg": 53.2,
		"vitamin_a_rae_ug": 11,
		"vitamin_b1_mg": 0.087,
		"vitamin_b2_mg": 0.04,
		"vitamin_b3_mg": 0.282,
		"vitamin_b6_mg": 0.06,
		"folate_ug": 30,
		"vitamin_e_mg": 0.18,
		"vitamin_k_ug": 0,
	},
}


def catalog():
	return {
		"version": CATALOG_VERSION,
		"source": SOURCE_NAME,
		"source_url": SOURCE_URL,
		"mass_basis": "edible_portion",
		"max_mass_g": MAX_MASS_G,
		"mass_step_g": 0.1,
		"nutrient_definitions": {key: value.copy() for key, value in NUTRIENT_DEFINITIONS.items()},
		"foods": {
			name: {
				**food,
				"nutrients_per_100g": NUTRIENTS_PER_100G[name].copy(),
				"source_url": f"https://fdc.nal.usda.gov/food-details/{food['fdc_id']}/nutrients",
			}
			for name, food in FOODS.items()
		},
	}


def calculate_nutrition(masses_g, counts, include_nutrients=False):
	if not masses_g:
		return None
	if any(counts.get(name, 0) <= 0 for name in masses_g):
		raise AppError(
			422, "undetected_category", "Вес можно указать только для обнаруженных фруктов."
		)

	reference = catalog()
	items = {}
	total = Decimal(0)
	nutrient_totals = dict.fromkeys(NUTRIENT_DEFINITIONS, Decimal(0))
	for name, food in reference["foods"].items():
		if name not in masses_g:
			continue

		# Масса относится ко всей категории, поэтому число детекций в формулу не входит.
		mass = Decimal(str(masses_g[name]))
		kcal = (mass * food["kcal_per_100g"] / 100).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
		items[name] = {**food, "mass_g": float(mass), "kcal": float(kcal)}
		total += kcal
		if include_nutrients:
			coefficients = reference["foods"][name]["nutrients_per_100g"]
			values = {
				key: (mass * Decimal(str(value)) / 100).quantize(
					Decimal("0.001"), rounding=ROUND_HALF_UP
				)
				for key, value in coefficients.items()
			}
			items[name]["nutrients_per_100g"] = coefficients
			items[name]["nutrients"] = {key: float(value) for key, value in values.items()}
			for key, value in values.items():
				nutrient_totals[key] += value

	missing = [name for name, count in counts.items() if count > 0 and name not in items]
	result = {
		"catalog_version": reference["version"],
		"source": reference["source"],
		"source_url": reference["source_url"],
		"mass_basis": reference["mass_basis"],
		"items": items,
		"total_kcal": float(total),
		"complete": not missing,
		"missing_classes": missing,
	}
	if include_nutrients:
		result.update(
			include_nutrients=True,
			nutrient_definitions=reference["nutrient_definitions"],
			total_nutrients={key: float(value) for key, value in nutrient_totals.items()},
		)
	return result
