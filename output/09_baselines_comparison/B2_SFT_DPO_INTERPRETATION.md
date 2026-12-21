# B2 Bonus — SFT vs. DPO

    Model   N  Copied outputs  Copy rate (%)  All-output ROUGE-1  Non-copy N  Non-copy ROUGE-1
Final SFT 500              40            8.0            0.263239         460          0.264119
      DPO 500             110           22.0            0.255807         390          0.259166

DPO has a higher overlap-copy rate than SFT (22.00% vs. 8.00%). The absolute SFT–DPO ROUGE-1 gap is 0.007431 across all outputs and 0.004953 after each system's copied outputs are excluded. This reduction indicates that source-copying contributes to the apparent difference; the remaining non-copy gap is the more relevant comparison of generated summaries. It does not by itself prove that copying explains all of the difference.
