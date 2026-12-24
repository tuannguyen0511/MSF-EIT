# Part D: registered comparisons

D_mask, one failed electrode, mean over 16 electrodes and D = 2, 4, 7 degrees; difference [90% CI].

- Seed 42 (primary): H1 MSF-geo minus MSF-nom +0.0068 [+0.0063, +0.0072]: met. H2 MSF-geo minus B2-geo -0.0109 [-0.0122, -0.0095]: equivalent (+-0.02).
- Seed 43: H1 MSF-geo minus MSF-nom +0.0071 [+0.0067, +0.0076]: met. H2 MSF-geo minus B2-geo -0.0093 [-0.0106, -0.0080]: equivalent (+-0.02).
- Seed 44: H1 MSF-geo minus MSF-nom +0.0067 [+0.0063, +0.0072]: met. H2 MSF-geo minus B2-geo -0.0125 [-0.0138, -0.0111]: equivalent (+-0.02).
- Seed 42: identical training inputs in all arms: yes.
- Seed 43: identical training inputs in all arms: yes.
- Seed 44: identical training inputs in all arms: yes.

D_mask means (|S| = 0, 1, 2 by displacement):

```
faults           0                           1                           2                     
D                0      2      4      7      0      2      4      7      0      2      4      7
model                                                                                          
B2-FA_s42    0.811    NaN    NaN    NaN  0.763    NaN    NaN    NaN  0.710    NaN    NaN    NaN
B2-FA_s43    0.811    NaN    NaN    NaN  0.763    NaN    NaN    NaN  0.710    NaN    NaN    NaN
B2-FA_s44    0.810    NaN    NaN    NaN  0.762    NaN    NaN    NaN  0.708    NaN    NaN    NaN
B2-geo_s42   0.819  0.818  0.813  0.789  0.778  0.777  0.773  0.751  0.730  0.730  0.725  0.702
B2-geo_s43   0.819  0.818  0.813  0.788  0.778  0.777  0.772  0.750  0.730  0.730  0.724  0.701
B2-geo_s44   0.819  0.818  0.812  0.788  0.778  0.778  0.773  0.750  0.731  0.731  0.725  0.702
B2-nom_s42   0.815  0.809  0.790  0.743  0.774  0.766  0.745  0.693  0.725  0.718  0.696  0.640
B2-nom_s43   0.814  0.807  0.789  0.740  0.772  0.764  0.744  0.691  0.723  0.716  0.694  0.636
B2-nom_s44   0.814  0.808  0.790  0.742  0.773  0.766  0.745  0.693  0.725  0.717  0.696  0.641
MSF-FA_s42   0.812    NaN    NaN    NaN  0.772    NaN    NaN    NaN  0.720    NaN    NaN    NaN
MSF-FA_s43   0.813    NaN    NaN    NaN  0.776    NaN    NaN    NaN  0.726    NaN    NaN    NaN
MSF-FA_s44   0.813    NaN    NaN    NaN  0.774    NaN    NaN    NaN  0.723    NaN    NaN    NaN
MSF-geo_s42  0.820  0.817  0.807  0.778  0.784  0.778  0.764  0.726  0.739  0.731  0.713  0.670
MSF-geo_s43  0.820  0.817  0.807  0.778  0.785  0.779  0.765  0.728  0.740  0.732  0.715  0.672
MSF-geo_s44  0.819  0.816  0.806  0.775  0.783  0.777  0.762  0.724  0.737  0.729  0.711  0.668
MSF-nom_s42  0.819  0.814  0.800  0.762  0.783  0.776  0.758  0.715  0.738  0.729  0.709  0.661
MSF-nom_s43  0.819  0.814  0.801  0.764  0.783  0.776  0.759  0.715  0.738  0.730  0.710  0.661
MSF-nom_s44  0.818  0.814  0.799  0.762  0.782  0.775  0.757  0.712  0.735  0.727  0.707  0.658
ZF_s42       0.820  0.814  0.797  0.757  0.783  0.776  0.757  0.709  0.732  0.725  0.707  0.657
ZF_s43       0.821  0.815  0.798  0.757  0.783  0.776  0.757  0.711  0.731  0.725  0.707  0.658
ZF_s44       0.820  0.814  0.797  0.756  0.782  0.775  0.756  0.709  0.731  0.725  0.707  0.657
```
