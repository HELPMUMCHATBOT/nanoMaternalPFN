# Nigerian cohort releases

The author expressly authorized public GitHub release of the aggregate evidence for both packages. The benchmark used the four openly published sources below. The source owners' public pages identify the data and reuse terms.

| Source | Dataset and reuse terms |
|---|---|
| Kaduna CEGROMS | Kana and colleagues (2022), *Biomass fuel use and birth weight among term births in Nigeria*. The [PLOS article](https://journals.plos.org/globalpublichealth/article?id=10.1371/journal.pgph.0000419) states CC0 and lists the CEGROMS dataset as [S1 Data](https://doi.org/10.1371/journal.pgph.0000419.s006). |
| Lagos magnesium sulfate trial | Olumodeji (2026), [Mendeley Data, version 1](https://data.mendeley.com/datasets/vc624fd3mn/1), CC BY 4.0. |
| Lagos psychoprophylaxis trial | Olumodeji (2025), [Mendeley Data, version 1](https://data.mendeley.com/datasets/pfpgjz639j/1), CC BY 4.0. |
| Four-state Right-sizing Incentives replication | Okeke (2026), [Mendeley Data, version 1](https://data.mendeley.com/datasets/293rs7gtpf/1), CC BY 4.0. |

The public versions of nigeria-family.zip and small-pilot.zip contain our aggregate evaluation results, training and execution receipts, and study code. We inspected all 323 archive members. The files include no patient records, row-level prediction exports, credentials, private datasets, or model weights. For cohort and endpoint pairs with small reported subgroup cells, we removed the subgroup breakdown and its complementary cells. We retained overall estimates where their own counts met the threshold. We removed per-draw event counts from selected receipts and replaced an internal bucket name with a placeholder. Existing run hashes identify the original artifacts. The public archive hashes are in the [inventory](review-archive/inventory.csv).
