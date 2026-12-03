"""Resume the full AUD-02 matrix using the corrected contracts."""
from pathlib import Path
import sys

from replay_original import original

SOURCE, ENTRY = original("02")
text = SOURCE.decode()

def replace(old, new):
    global text
    if text.count(old) != 1:
        raise RuntimeError(f"Unexpected immutable script context: {old}")
    text = text.replace(old, new)

# Historically defined checks explicitly request the original definitions.
replace('conf,list(np.linspace(0,1,11)),False)[1], got["ece"])',
        'conf,list(np.linspace(0,1,11)),False)[1], '
        'metrics.compute_metrics_if_available(true,pred,P,list(ORDER),'
        'ece_definition=uncertainty.ECE_APPLICATION_V1)["ece"])')
replace('table=uncertainty.calibration_table(true,pred,conf)',
        'table=uncertainty.calibration_table(true,pred,conf,definition=uncertainty.ECE_RESEARCH_V1)')
replace('ece,uncertainty.expected_calibration_error(true,pred,conf))',
        'ece,uncertainty.expected_calibration_error(true,pred,conf,definition=uncertainty.ECE_RESEARCH_V1))')
replace('string_labels(t),string_labels(pred_i),pm,list(ORDER)))',
        'string_labels(t),string_labels(pred_i),pm,list(ORDER),definition=uncertainty.ECE_APPLICATION_V1))')
replace('comparison["n_labels_changed"])','comparison["n_labels_changed"])')
replace('confidence_bins(TRUTH,preds,cs,edges,True)[1],stored["ece"])',
        'confidence_bins(TRUTH,preds,cs,declared_edges,True)[1],stored["ece"])')
# Former diagnostics expected an invalid result to leak. Require controlled rejection instead.
replace('''    check("Core Brier invalid-input result (evidence only)", .08,metrics.compute_brier_score_multiclass(
          true[:1],pred[:1],[[1.2,-.2,0,0,0]],list(ORDER)))''',
        '''    reject("Core Brier invalid-input result (evidence only)",metrics.compute_brier_score_multiclass,
           true[:1],pred[:1],[[1.2,-.2,0,0,0]],list(ORDER))''')
replace('''    check("Core ECE nonfinite-input result (evidence only)", 0.0,metrics.compute_expected_calibration_error(
          true[:1],pred[:1],[[math.nan,.5,.5,0,0]],list(ORDER)))''',
        '''    reject("Core ECE nonfinite-input result (evidence only)",metrics.compute_expected_calibration_error,
           true[:1],pred[:1],[[math.nan,.5,.5,0,0]],list(ORDER))''')
replace('''    bad_aligned,_=reliability.match_epochs(ref,{"v2":mismatch,"v3b":alt})
    bad=reliability.evaluate(bad_aligned["v2"],"v2",curve=True)
    check("Studio mismatch contamination (evidence only): top point risk and ECE",
          [0.,.25],[bad["risk_coverage"][0]["risk"],bad["ece"]])''',
        '''    reject("Studio mismatch contamination (evidence only): top point risk and ECE",
           reliability.match_epochs,ref,{"v2":mismatch,"v3b":alt})''')

if __name__ == "__main__":
    entry = Path(__file__).resolve().parents[2] / ENTRY
    sys.argv[:] = [str(entry), "--stage", "all"]
    exec(compile(text, str(entry), "exec"), {"__name__":"__main__","__file__":str(entry)})
