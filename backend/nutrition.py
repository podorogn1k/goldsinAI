"""Калорийность сырых фруктов по USDA FoodData Central, SR Legacy (04/2018)."""

from decimal import Decimal, ROUND_HALF_UP

from .errors import AppError

CATALOG_VERSION = "usda-sr-legacy-2018-v1"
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


def catalog():
	return {
		"version": CATALOG_VERSION,
		"source": SOURCE_NAME,
		"source_url": SOURCE_URL,
		"mass_basis": "edible_portion",
		"max_mass_g": MAX_MASS_G,
		"mass_step_g": 0.1,
		"foods": {
			name: {
				**food,
				"source_url": f"https://fdc.nal.usda.gov/food-details/{food['fdc_id']}/nutrients",
			}
			for name, food in FOODS.items()
		},
	}


def calculate_nutrition(masses_g, counts):
	if not masses_g:
		return None
	if any(counts.get(name, 0) <= 0 for name in masses_g):
		raise AppError(
			422, "undetected_category", "Вес можно указать только для обнаруженных фруктов."
		)

	reference = catalog()
	items = {}
	total = Decimal(0)
	for name, food in reference["foods"].items():
		if name not in masses_g:
			continue

		# Масса относится ко всей категории, поэтому число детекций в формулу не входит.
		mass = Decimal(str(masses_g[name]))
		kcal = (mass * food["kcal_per_100g"] / 100).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
		items[name] = {**food, "mass_g": float(mass), "kcal": float(kcal)}
		total += kcal

	missing = [name for name, count in counts.items() if count > 0 and name not in items]
	return {
		"catalog_version": reference["version"],
		"source": reference["source"],
		"source_url": reference["source_url"],
		"mass_basis": reference["mass_basis"],
		"items": items,
		"total_kcal": float(total),
		"complete": not missing,
		"missing_classes": missing,
	}
