# Master data

What is entered in the master-data tables of `data/records.db`. The values are
in [`master-data.yaml`](master-data.yaml), from which they were loaded on
2026-10-26. The German names are kept where they are what a grower says.

**Where the data comes from**
- **Invented** for the test corpus, in the style of the 2020–21 transcripts:
  fields, carts and crops. They belong to one business and cannot be looked up.
- **Real, looked up:** plant protection products, from the BVL database (the
  German registration authority), and fertilisers, from the manufacturers' pages.

## Fields `felder`

A *Haus* is a greenhouse; a *Schiff* is one bay of a large multi-bay greenhouse.

| Name | Area (m²) |
|---|---|
| Haus 2, Haus 3, Haus 4, Haus 5 | 750 each |
| Haus 16, Haus 17 | 800 each |
| Schiff 9, Schiff 10, Schiff 11, Schiff 12 | 1500 each |
| Schiff 22, Schiff 23 | 800 each |

## Watering carts `giesswagen`

One cart per field. A grower names the cart by its field ("Schiff zwölf"), so
every cart answers to its field's name, written with digits and in words,
because the transcriber may produce either.

| Name | Also called | Field | Control | Speed |
|---|---|---|---|---|
| Gießwagen Haus 2 | Haus 2, Haus zwei | Haus 2 | stepped | steps 1–5 = 2, 4, 6, 8, 10 m/min |
| Gießwagen Haus 3 | Haus 3, Haus drei | Haus 3 | stepped | as above |
| Gießwagen Haus 4 | Haus 4, Haus vier | Haus 4 | stepped | as above |
| Gießwagen Haus 5 | Haus 5, Haus fünf | Haus 5 | stepped | as above |
| Gießwagen Haus 16 | Haus 16, Haus sechzehn | Haus 16 | stepped | as above |
| Gießwagen Haus 17 | Haus 17, Haus siebzehn | Haus 17 | stepped | as above |
| Gießwagen Schiff 9 | Schiff 9, Schiff neun | Schiff 9 | stepless | 1 % = 0.5 m/min, 100 % = 20 m/min |
| Gießwagen Schiff 10 | Schiff 10, Schiff zehn | Schiff 10 | stepless | as above |
| Gießwagen Schiff 11 | Schiff 11, Schiff elf | Schiff 11 | stepless | as above |
| Gießwagen Schiff 12 | Schiff 12, Schiff zwölf | Schiff 12 | stepless | as above |
| Gießwagen Schiff 22 | Schiff 22, Schiff zweiundzwanzig | Schiff 22 | stepless | as above |
| Gießwagen Schiff 23 | Schiff 23, Schiff dreiundzwanzig | Schiff 23 | stepless | as above |

A stepped cart's speed is said as a step ("Stufe drei"), a stepless cart's as a
percentage ("sechzig Prozent"). Boom width and flow rate are left empty: they
are optional and nothing uses them yet.

## Crops `kulturen`

One row per batch.

| Batch | Plant | Field | Status |
|---|---|---|---|
| K26-01 | Callunen (heather) | Schiff 9 | active |
| K26-02 | Callunen (heather) | Schiff 10 | active |
| K26-03 | Lavendel (lavender) | Schiff 11 | active |
| K26-04 | Lavendel (lavender) | Schiff 12 | active |
| K26-05 | Cuphea (cigar plant) | Haus 4 | active |
| K26-06 | Iberis (candytuft) | Haus 2 | active |
| K26-07 | Armeria (sea thrift) | Haus 3 | active |
| K26-08 | Nelken (carnations) | Haus 5 | active |
| K26-09 | Tomaten (tomatoes) | Haus 16 | active |
| K26-10 | Gurken (cucumbers) | Haus 17 | active |
| K26-11 | Salat (lettuce) | Schiff 22 | active |
| K26-12 | Basilikum (basil) | Schiff 23 | active |
| K25-07 | Callunen (heather) | Schiff 9 | finished (an old batch) |

## Plant protection products `pflanzenschutzmittel`

All five are registered plant protection products and approved for
ornamentals. None has a pre-harvest interval in days: for ornamentals the
authority sets none.

| Name | Also called | What it is | Registration no. |
|---|---|---|---|
| Serenade ASO | Serenade | fungicide (biological) | 007918-00 |
| NeemAzal-T/S | NeemAzal | insecticide (neem-based) | 024436-00 |
| Cuprozin progress | Cuprozin | fungicide (copper) | 006895-00 |
| SWITCH | — | fungicide | 034419-00 |
| ASKON | — | fungicide | 006902-00 |

## Fertilisers `duengemittel`

All five are bought products, each dosed as an EC value or in grams per litre.

| Name | Also called | What it is |
|---|---|---|
| Universol grün | grün | water-soluble fertiliser, high in nitrogen |
| Universol violett | violett | water-soluble fertiliser, high in potassium |
| Peters Professional Foliar Feed | Foliar Feed | fertiliser sprayed on leaves |
| Plantaktiv Starter 151 | Plant Starter | starter fertiliser for freshly potted plants |
| Agroleaf Power Calcium | Calcium, Agroleaf Calcium | calcium fertiliser |

"Plant Starter" in the transcripts is taken to mean Hauert's Plantaktiv
Starter 151, the professional product of that name.

## Users `benutzer`

Empty: no record refers to a user.

## Deliberately not in the lists

These are used in the corpus as **wrong data**: a grower names them, the system
finds no entry and has to ask. Most come from the transcripts; Previcur and
Kalkammonsalpeter are common products added for variety.

| Kind | Names |
|---|---|
| Products | Pentasil, Mogeton (registration ended 2018), Dazide (ended 2021), BIOVIN, Previcur |
| Fertilisers | Osmocote, WUXAL, Triabon, Lebosol, Universol rot, Kalkammonsalpeter |
| Places | Haus 1, 7, 8, 19; Schiff 6, 25, 30, 40 |
