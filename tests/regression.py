"""一時作業ディレクトリで実際のはじむ本体を使う。"""
from pathlib import Path
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parents[1]
exe = Path(sys.argv[1]).resolve()
plugin = (root / ("hajimu_nn" + ".hjp")).as_posix()

def run(source):
    path = work / "test.jp"
    path.write_text(f'取り込む "{plugin}" として P\n' + source, encoding="utf8")
    result = subprocess.run([exe, path], cwd=work, text=True, capture_output=True, timeout=30)
    assert result.returncode == 0, (result.stdout, result.stderr)
    return result.stdout.strip().splitlines()

def reject(calls):
    checks = []
    for call in calls:
        checks.append(f'print(is_null(P{call}))')
        checks.append('print(P["last_error"]() != "")')
    results = run("\n".join(checks))
    assert results == ["真"] * len(checks), list(zip(checks, results))

with tempfile.TemporaryDirectory() as temp:
    work = Path(temp)
    demo=(root/"examples/workflow.jp").read_text(encoding="utf8")
    assert run(demo.split("\n",1)[1])==["[1, 8, 4, 2]","8","3"]
    invalid=[
        '["ensemble_proba"]([r],x,[1])',
        '["ensemble_predict"]([a,c],x,[1,1])',
        '["ensemble_stddev"]([a,b],x,[-1,2])',
        '["ensemble_predict"]([a],x,[0])',
        '["ensemble_predict"]([a,b],x,[1])',
        '["ensemble_predict"]([a,r],x,[1,1])',
        '["hidden_features"](b,x,0)',
        '["hidden_features"](a,x,1)',
        '["layer_sizes"](0)',
        '["uncertain_rows"](r,x,1)',
        '["uncertain_rows"](a,x,5)',
        '["ensemble_proba"]([],x,[])',
    ]
    result=run("""
var x=[[-1],[0],[1],[1]]
var y=[10,20,20,20]
var a=P["fit_classifier"](x,y,[["epochs",5],["hidden",[3]],["activation","tanh"]])
var b=P["fit_classifier"](x,y,[["epochs",3],["hidden",[]]])
var c=P["fit_classifier"](x,[10,30,30,30],[["epochs",1]])
var r=P["fit_regressor"](x,[2,2,2,2],[["epochs",1],["hidden",[]]])
var s=P["fit_regressor"](x,[6,6,6,6],[["epochs",1],["hidden",[]]])
var mixed=P["ensemble_proba"]([a,b],matrix(x),vector([1,3]))
var u=P["predict_proba"](a,x)[0][0]
var v=P["predict_proba"](b,x)[0][0]
print(abs(mixed[0][0]-(u+3*v)/4)<0.000000001)
var dev=P["ensemble_stddev"]([a,b],x,[1,3])[0][0]
print(abs(dev*dev-3*(u-v)*(u-v)/16)<0.000000001)
print(P["ensemble_predict"]([a,b],x,[0,1])==P["predict"](b,x))
print(P["layer_sizes"](a)==[1,3,2])
print(P["hidden_features"](a,x,0)[2]==P["hidden_features"](a,x,0)[3])
print(P["uncertain_rows"](a,[[1],[1],[1]],2)==[0,1])
var left=P["predict"](r,x)[0]
var right=P["predict"](s,x)[0]
print(abs(P["ensemble_predict"]([r,s],x,[1,3])[0]-(left+3*right)/4)<0.000000001)
print(abs(P["ensemble_stddev"]([r,s],x,[1,1])[0][0]-abs(left-right)/2)<0.000000001)
"""+"".join(f'print(is_null(P{call}))\nprint(P["last_error"]()!="")\n' for call in invalid))
    assert result==["真"]*(8+2*len(invalid)),result
    demo=(root/"examples/advanced.jp").read_text(encoding="utf8")
    assert run(demo.replace('取り込む "./hajimu_nn.hjp" として NN','').replace('NN[','P['))==["20"]
    # 別プロセスで保存済みの状態を復元し、入力不一致や復元失敗時にも元の状態を保持する。
    result=run("""
var model=P["load_checkpoint"]("progress.hnc")
print(P["can_resume"](model))
var rows=[[0,0],[0,1],[1,0],[1,1],[2,2]]
print(is_null(P["resume"](model,rows,[0,0,1,1,0],1)))
print(is_null(P["resume"](model,rows,[0,1,1,0,0],9999)))
print(P["best_epoch"](model)==12)
print(P["save"](model,"normal.hnn"))
var prediction=P["load"]("normal.hnn")
print(P["can_resume"](prediction)==false)
print(is_null(P["save_checkpoint"](prediction,"progress.hnc")))
var x=[[1],[2],[4],[8],[16]]
var y=[2,4,8,16,32]
var reg=P["fit_regressor"](x,y,[["checkpoint",true],["batch",2],["epochs",3]])
print(P["save_checkpoint"](reg,"学習.hnc"))
var next_model=P["resume"](P["load_checkpoint"]("学習.hnc"),x,y,5)
var direct=P["fit_regressor"](x,y,[["checkpoint",true],["batch",2],["epochs",8]])
print(P["history"](direct)==P["history"](next_model))
print(P["predict"](direct,x)==P["predict"](next_model,x))
""")
    assert result==["真"]*10,result
    data=(work/"progress.hnc").read_text().split()
    assert data[-1]=="END"
    (work/"bad.hnc").write_text(" ".join(data[:-2]+["-1","END"]))
    (work/"short.hnc").write_text(" ".join(data[:-1]))
    reject(['["学習状態読込"]("bad.hnc")','["load_checkpoint"]("short.hnc")',
            '["load_checkpoint"]("normal.hnn")','["load"]("progress.hnc")',
            '["fit_regressor_valid"]([[1]],[1],[["checkpoint",true]],[[2]],[2])',
            '["fit_regressor"]([[1]],[1],[["checkpoint",1]])'])
    result = run("""
var inputs = [[0,0],[0,1],[1,0],[1,1]]
var labels = [3,9,9,3]
var opts = [["hidden",[8]],["activation","tanh"],["epochs",300],["learning_rate",0.03],["seed",7]]
var model = P["分類学習"](matrix(inputs),vector(labels),opts)
print(P["予測"](model,inputs)==labels)
print(P["classes"](model)==[3,9])
print(P["評価"](model,inputs,labels)[1]==1)
var probs = P["predict_proba"](model,inputs)
print(abs(probs[0][0]+probs[0][1]-1)<0.000001)
print(P["学習履歴"](model)[299][1]<P["history"](model)[0][1])
print(P["save"](model,"分類.hnn"))
var another = P["fit_classifier"](inputs,labels,opts)
print(P["確率予測"](another,inputs)==probs)
print(is_null(P["predict"](model,[[1]])))
print(P["release"](model))
print(is_null(P["解放"](model)))
var features=astype(matrix([[1],[2],[3],[4],[5],[6]]),"f32")
var targets=vector([3,5,7,9,11,13])
var reg=P["検証付回帰学習"](features,targets,[["隠れ層",[]],["学習率",0.05],["反復数",500],["打切り",60]],[[7],[8]],[15,17])
print(P["評価"](reg,[[9],[10]],[19,21])[2]>0.99)
print(P["最良反復"](reg)<=len(P["history"](reg)))
print(P["best_epoch"](reg)<500)
print(is_null(P["predict_proba"](reg,[[7]])))
print(P["保存"](reg,"reg.hnn"))
var folds=P["層化分割"]([1,1,1,2,2,2,3,3,3],0.2,0.2,2)
print(len(folds[0])==3)
print(P["take"](features,[0,3,1])==[[1],[4],[2]])
print(P["行抽出"](targets,[2,1])==[7,5])
print(P["列抽出"](inputs,[1,0])[1]==[1,0])
""")
    assert result == ["真"] * 19, result
    result = run("""
var classifier=P["読込"]("分類.hnn")
print(P["predict"](classifier,[[0,0],[1,0]]))
var regressor=P["load"]("reg.hnn")
print(abs(P["predict"](regressor,[[9]])[0]-19)<0.1)
""")
    assert result == ["[3, 9]","真"], result
    result=run("""
var x = [[1],[1],[1],[1]]
var y = [3,3,3,9]
var plain = P["fit_classifier"](x,y,[["hidden",[]],["epochs",100],["learning_rate",0.05]])
var weighted = P["分類学習"](x,y,[["hidden",[]],["epochs",100],["learning_rate",0.05],["クラス重み","balanced"]])
print(P["predict_proba"](plain,[[1]])[0][0]>0.7)
print(abs(P["predict_proba"](weighted,[[1]])[0][0]-0.5)<0.0001)
var manual=P["fit_classifier_valid"](x,y,[["hidden",[]],["epochs",1],["class_weight",vector([1,6])]],x,y)
var p=P["predict_proba"](manual,[[1]])[0]
print(p[1]>0.5)
print(abs(P["history"](manual)[0][2]+(3*log(p[0])+log(p[1]))/4)<0.000001)
print(P["時系列分割"](9,2,2,1)==[[[0,1,2,3],[5,6]],[[0,1,2,3,4,5],[7,8]]])
var table=[[1,1],[2,1],[3,1],[4,1],[5,1],[6,1]]
var target=[3,5,7,9,11,13]
var reg=P["fit_regressor"](table,target,[["epochs",300],["hidden",[]],["learning_rate",0.05]])
var before=P["predict"](reg,table)
var imp=P["置換重要度"](reg,table,target,10,42)
print(abs(imp[0]-P["evaluate"](reg,table,target)[1])<0.0000001)
print(imp[1][0][0]>1)
print(imp[1][1]==[0,0])
print(imp==P["permutation_importance"](reg,table,target,10,42))
print(P["predict"](reg,table)==before)
print(P["permutation_importance"](weighted,x,y,3,42)[1][0]==[0,0])
print(is_null(P["置換重要度"](weighted,x,[1,2,3,4],2,42)))
""")
    assert result==["真"]*12,result
    reject(['["time_series_split"](5,2,2,1)','["時系列分割"](8,2,0,1)',
            '["fit_classifier"]([[1],[2]],[0,1],[["class_weight",[1,0]]])',
            '["分類学習"]([[1],[2]],[0,1],[["クラス重み",[1,2,3]]])',
            '["fit_regressor"]([[1],[2]],[0,1],[["class_weight","balanced"]])'])
    import json
    parts = run("""
var ids=P["無作為分割"](11,0.2,0.25,9)
print(ids)
print(ids==P["random_split"](11,0.2,0.25,9))
var groups=[1,2,3,4,1,2,3,5,1,2,4]
var grouped=P["group_split"](vector(groups),0.2,0.2,8)
print(grouped)
print(groups[grouped[0][0]])
print(P["交差分割"](11,3,7))
""")
    random_ids=json.loads(parts[0])
    assert list(map(len,random_ids))==[6,2,3] and sorted(sum(random_ids,[]))==list(range(11))
    assert parts[1]=="真"
    grouped=json.loads(parts[2])
    labels=[1,2,3,4,1,2,3,5,1,2,4]
    assert sorted(sum(grouped,[]))==list(range(11)) and int(parts[3])==labels[grouped[0][0]]
    assert [len({labels[i] for i in block}) for block in grouped]==[3,1,1]
    random_cv=json.loads(parts[4])
    assert sorted(i for _,test in random_cv for i in test)==list(range(11))
    assert all(len(test) in (3,4) and sorted(train+test)==list(range(11)) for train,test in random_cv)
    reject(['["kfold"](4,5,42)','["random_split"](4,0.5,0.5,0)',
            '["群別分割"]([1,1,1],0,0.2,9)','["無作為分割"](2.5,0,0.2,9)'])
    cv = run("""
var cv=P["層化交差分割"](vector([1,2,1,2,1,2,1,2,1,2]),3,7)
print(cv)
print(cv==P["stratified_kfold"]([1,2,1,2,1,2,1,2,1,2],3,7))
print(P["group_kfold"]([1,2,2,1,3,3,3,4,5,5],3,7))
""")
    assert cv[1]=="真"
    for index in (0,2):
        folds=json.loads(cv[index])
        assert len(folds)==3 and sorted(i for _,test in folds for i in test)==list(range(10))
        for train,test in folds:
            assert test and sorted(train+test)==list(range(10))
            if index==0:
                assert {i%2 for i in test}=={0,1} and 3<=len(test)<=4
            else:
                groups=[1,2,2,1,3,3,3,4,5,5]
                assert not {groups[i] for i in train}.intersection(groups[i] for i in test)
    lines=(work/"reg.hnn").read_text().splitlines()
    lines[-1]="0 -1 -1"
    (work/"history.hnn").write_text("\n".join(lines))
    reject(['["load"]("history.hnn")','["群別交差分割"]([1,1,1],2,1)',
            '["stratified_kfold"]([1,2,2],2,1)','["group_kfold"]([1,2],1,0)'])
    (work / "short.hnn").write_bytes((work / "reg.hnn").read_bytes()[:80])
    (work / "bad.hnn").write_text("HNN1 4096 512 0 2 1 2048 0 1")
    reject(['["load"]("short.hnn")','["load"]("bad.hnn")','["load"]("missing")',
            '["fit_classifier"]([[1],[2]],[1,1],[])',
            '["fit_regressor"]([[1],[]],[1,2],[])',
            '["fit_classifier_valid"]([[1],[2]],[0,1],[],[[1]],[2])',
            '["fit_classifier"]([[1],[2]],[0,1],[["epochs",0]])',
            '["fit_regressor"]([[1]],[1],[["hidden",[2048,2048]]])',
            '["fit_regressor"]([[1]],[1],[["epochs",1],["反復数",1]])',
            '["take"]([4],[1])','["columns"]([[1,2]],[1,1])',
            '["stratified_split"]([0,1],0.2,0.2,42)'])
print("PASS nn: XOR, classification, regression, early stopping, reproducibility and reload")
