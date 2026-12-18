"""Frozen experiment design; standard library only."""
AGES=list(range(1000,20001,500))
MODELS=['D_fold_1','D_fold_2','D_fold_3']
FEEDBACK={'method':'gaussian','overlap':128}


def modern_influence(age):
    if age<=14000:return 1.
    if age>=60000:return .1
    return max(.1,min(1.,1.-(age-14000)/46000*.9))
