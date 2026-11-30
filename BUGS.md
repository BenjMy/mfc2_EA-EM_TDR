# Step 4 and Step 5 score K with two different RMSE definitions

Step 4 and Step 5 score K with two different RMSE definitions, so their minima can land on different K even though both use the same fits. I haven't fixed it, because which definition to keep is a decision for you.

I couldn't check your 110251 run directly, since that report isn't in the repo. I reproduced the mechanism with the real pipeline functions on synthetic stacks, and the committed ROPE report shows the same pattern (Step 4 best 0.05077, Step 5 K = 7 at 0.05352).

The two definitions
Step 4: it reports fit.rmse, which is the mean of the per-horizon RMSEs (PetroFit.rmse, em_methodology.py l.97-111).
Step 5: in global mode it ignores selection_rmse_by_k (that is only the localized-LOO curve). Instead run_select_assess recomputes one pooled RMSE over all probe observations from the same Step 4 fits and takes its argmin (step4_select.py l.207).