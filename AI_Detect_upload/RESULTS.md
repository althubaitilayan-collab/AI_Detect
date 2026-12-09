# Audio model results (audio_final.ipynb)

All numbers below were produced by the executed notebook in `notebooks/audio_final.ipynb` (tables are copied from its outputs by script).

## 1. Data and splits
```
orig train                :  1033 clips | real   549 | fake   484
orig val                  :   163 clips | real    91 | fake    72
orig OFFICIAL test        :   435 clips | real   212 | fake   223
extra train (no youtube)  :  6830 clips | real  3313 | fake  3517
extra val                 :   793 clips | real   393 | fake   400
extra HELD-OUT identities :  1692 clips | real   794 | fake   898
Held-out codec mix: {'none': 593, 'youtube': 282, 'mp3': 275, 'phone': 273, 'whatsapp': 269}
```
Training and validation are split by speaker identity, and the held-out identities (59) appear in neither. The official test set is the dataset's own split, so it may share speakers with the training data. Exact-duplicate audio was removed, and extra clips overlapping the official test set were dropped. Only 7 extra identities were new, so 253 original training clips of the 59 held-out identities were removed to keep the held-out set identity-disjoint.

## 2. Shortcut diagnostic (important caveat)
```
--- Shortcut diagnostic (no deep model) ---
Test accuracy: 0.9770 | Test ROC-AUC: 0.9948
⚠️ Easy shortcuts exist in the original audio - rely on the held-out-identity results.
```
A model using only clip length, loudness and bandwidth already separates real from fake on the original test set. The dataset therefore contains easy shortcuts, and the very high clean-audio scores below must not be read as proof of real-world detection ability.

## 3. Does the extra data help robustness? (3 seeds each, mean ± std)
```
original data only original + extra data
val worst-case bal.acc       0.9306 ± 0.0012       0.9469 ± 0.0007
TEST mean bal.acc            0.9523 ± 0.0035       0.9692 ± 0.0021
TEST worst-case bal.acc      0.8498 ± 0.0321       0.8930 ± 0.0026
TEST worst false-pos rate    0.2516 ± 0.0913       0.1418 ± 0.0389
```
The notebook selected "original + extra data" using validation data only.

## 4. Final system: ensemble of 3 heads, thresholds chosen on validation data
Thresholds: **Suspicious >= 0.364**, **Likely Fake >= 0.769** (Likely Fake wrongly flags about 1% of real validation clips; Suspicious-or-above catches 97% of fake validation clips).

### 4a. Official test set (435 clips: 212 real, 223 fake)
| Condition | n | Real → Authentic | Real → Suspicious | Real → Likely Fake (95% upper) | Fake → Authentic (95% upper) | Fake → Likely Fake | AUC |
|---|---|---|---|---|---|---|---|
| clean | 435 | 100.0% | 0.0% | 0.0% (1.8%) | 0.0% (1.7%) | 100.0% | 1.000 |
| white_noise_20dB | 435 | 94.8% | 3.8% | 1.4% (4.1%) | 0.9% (3.2%) | 96.4% | 0.996 |
| white_noise_10dB | 435 | 84.0% | 10.4% | 5.7% (9.6%) | 1.8% (4.5%) | 89.7% | 0.979 |
| pink_noise_10dB | 435 | 95.8% | 3.3% | 0.9% (3.4%) | 5.4% (9.2%) | 79.4% | 0.989 |
| brown_noise_10dB (unseen type) | 435 | 99.5% | 0.0% | 0.5% (2.6%) | 0.4% (2.5%) | 97.3% | 1.000 |
| babble_10dB (other speakers) | 435 | 92.5% | 6.1% | 1.4% (4.1%) | 4.9% (8.6%) | 86.1% | 0.988 |
| reverb_rt60_0.6 | 435 | 92.9% | 4.2% | 2.8% (6.0%) | 2.2% (5.1%) | 92.4% | 0.994 |
| phone_band_300-3400Hz | 435 | 100.0% | 0.0% | 0.0% (1.8%) | 0.0% (1.7%) | 100.0% | 1.000 |
| loud_clipped_+9dB | 435 | 100.0% | 0.0% | 0.0% (1.8%) | 0.0% (1.7%) | 99.1% | 1.000 |
| mp3_64k | 435 | 100.0% | 0.0% | 0.0% (1.8%) | 0.0% (1.7%) | 99.1% | 1.000 |
| aac_32k | 435 | 99.5% | 0.5% | 0.0% (1.8%) | 0.0% (1.7%) | 100.0% | 1.000 |
| opus_16k | 435 | 100.0% | 0.0% | 0.0% (1.8%) | 0.0% (1.7%) | 100.0% | 1.000 |
| vorbis_32k (unseen codec) | 435 | 100.0% | 0.0% | 0.0% (1.8%) | 0.0% (1.7%) | 99.6% | 1.000 |
| chain: whatsapp-like (noise 20dB + opus 16k) | 435 | 93.4% | 5.2% | 1.4% (4.1%) | 0.0% (1.7%) | 98.7% | 0.999 |
| chain: noisy room (reverb + babble 15dB + mp3 32k) | 435 | 80.7% | 12.3% | 7.1% (11.3%) | 2.7% (5.7%) | 92.4% | 0.982 |

### 4b. Held-out speaker identities (never used in training or validation)
| Condition | n | Real → Authentic | Real → Suspicious | Real → Likely Fake (95% upper) | Fake → Authentic (95% upper) | Fake → Likely Fake | AUC |
|---|---|---|---|---|---|---|---|
| heldout_ids | mp3 | 275 | 99.2% | 0.8% | 0.0% (2.9%) | 0.0% (2.5%) | 100.0% | 1.000 |
| heldout_ids | clean | 593 | 100.0% | 0.0% | 0.0% (1.4%) | 0.0% (1.2%) | 100.0% | 1.000 |
| heldout_ids | phone | 273 | 100.0% | 0.0% | 0.0% (2.6%) | 0.0% (2.8%) | 98.5% | 1.000 |
| heldout_ids | whatsapp | 269 | 98.4% | 1.6% | 0.0% (3.0%) | 0.0% (2.6%) | 100.0% | 1.000 |
| heldout_ids | youtube (unseen codec) | 282 | 99.2% | 0.8% | 0.0% (2.9%) | 0.0% (2.4%) | 100.0% | 1.000 |
| heldout_ids | clean + white_noise_10dB | 593 | 88.1% | 6.7% | 5.2% (8.5%) | 3.1% (5.6%) | 89.2% | 0.978 |
| heldout_ids | clean + babble_10dB | 593 | 90.3% | 6.7% | 3.0% (5.8%) | 5.2% (8.2%) | 84.6% | 0.982 |
| heldout_ids | clean + reverb_rt60_0.6 | 593 | 95.2% | 3.0% | 1.9% (4.3%) | 1.5% (3.6%) | 93.5% | 0.995 |

**Worst cases:** real clip called Likely Fake up to 7.1% (noisy-room chain, 95% upper bound 11.3%); fake clip called Likely Authentic up to 5.4% (pink noise 10 dB, 95% upper bound 9.2%). If only 1% of videos are fake, a Likely Fake flag would be right only about 12% of the time in the noisy-room condition and 46% in 10 dB pink noise; on clean audio no false flags were observed.

## 5. Results at the fixed report thresholds (0.5 / 0.7), single selected head, nothing tuned
### 5a. Official test set
| Condition | Acc @0.5 | Recall @0.5 | FPR @0.5 | Acc @0.7 | Recall @0.7 | FPR @0.7 |
|---|---|---|---|---|---|---|
| clean | 100.0% | 100.0% | 0.0% | 100.0% | 100.0% | 0.0% |
| white_noise_20dB | 98.4% | 98.2% | 1.4% | 97.2% | 96.0% | 1.4% |
| white_noise_10dB | 93.1% | 96.0% | 9.9% | 93.3% | 91.0% | 4.2% |
| pink_noise_10dB | 91.5% | 84.8% | 1.4% | 89.2% | 79.8% | 0.9% |
| brown_noise_10dB (unseen type) | 98.2% | 96.9% | 0.5% | 97.9% | 96.4% | 0.5% |
| babble_10dB (other speakers) | 92.4% | 87.4% | 2.4% | 90.6% | 83.9% | 2.4% |
| reverb_rt60_0.6 | 95.4% | 94.2% | 3.3% | 94.5% | 90.6% | 1.4% |
| phone_band_300-3400Hz | 100.0% | 100.0% | 0.0% | 100.0% | 100.0% | 0.0% |
| loud_clipped_+9dB | 99.8% | 99.6% | 0.0% | 99.5% | 99.1% | 0.0% |
| mp3_64k | 99.5% | 99.1% | 0.0% | 99.5% | 99.1% | 0.0% |
| aac_32k | 100.0% | 100.0% | 0.0% | 100.0% | 100.0% | 0.0% |
| opus_16k | 100.0% | 100.0% | 0.0% | 100.0% | 100.0% | 0.0% |
| vorbis_32k (unseen codec) | 99.8% | 99.6% | 0.0% | 99.8% | 99.6% | 0.0% |
| chain: whatsapp-like (noise 20dB + opus 16k) | 99.3% | 100.0% | 1.4% | 98.2% | 97.8% | 1.4% |
| chain: noisy room (reverb + babble 15dB + mp3 32k) | 92.2% | 93.3% | 9.0% | 92.4% | 90.6% | 5.7% |

### 5b. Held-out speaker identities
| Condition | Acc @0.5 | Recall @0.5 | FPR @0.5 | Acc @0.7 | Recall @0.7 | FPR @0.7 |
|---|---|---|---|---|---|---|
| heldout_ids | mp3 | 100.0% | 100.0% | 0.0% | 100.0% | 100.0% | 0.0% |
| heldout_ids | clean | 100.0% | 100.0% | 0.0% | 100.0% | 100.0% | 0.0% |
| heldout_ids | phone | 100.0% | 100.0% | 0.0% | 98.9% | 97.7% | 0.0% |
| heldout_ids | whatsapp | 99.6% | 100.0% | 0.8% | 100.0% | 100.0% | 0.0% |
| heldout_ids | youtube (unseen codec) | 100.0% | 100.0% | 0.0% | 100.0% | 100.0% | 0.0% |
| heldout_ids | clean + white_noise_10dB | 93.9% | 94.8% | 7.1% | 92.6% | 90.7% | 5.2% |
| heldout_ids | clean + babble_10dB | 90.7% | 85.5% | 3.0% | 89.4% | 82.7% | 2.6% |
| heldout_ids | clean + reverb_rt60_0.6 | 96.3% | 94.8% | 1.9% | 95.6% | 92.9% | 1.1% |

```
threshold 0.5: mean accuracy 0.9740 | worst accuracy 0.9073 ('heldout_ids | clean + babble_10dB') | worst FPR 0.0991 ('white_noise_10dB')
threshold 0.7: mean accuracy 0.9690 | worst accuracy 0.8920 ('pink_noise_10dB') | worst FPR 0.0566 ('chain: noisy room (reverb + babble 15dB + mp3 32k)')
worst real->Likely Fake: 0.0566 ('chain: noisy room (reverb + babble 15dB + mp3 32k)') | worst fake->Likely Authentic: 0.1525 ('pink_noise_10dB')
```

## 6. Not yet done
- The sanity checks (cross-source tests and shuffled-label control) were not run.
- No external clips (Arabic speech, WhatsApp recordings, other voice generators) were tested; the optional notebook cell was skipped.
- All data derives from FakeAVCeleb, so generalisation to unseen voice-cloning systems and to Arabic is unverified.
