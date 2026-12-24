"""Run or resume the fixed local queue. A live pilot may still own the GPU."""

from tools.sft_followup import study

if __name__ == "__main__":
    study.run()
    print(study.OUTPUT / "report.json")
