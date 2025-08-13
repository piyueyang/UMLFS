# shellcheck disable=SC2068
gamma1=(0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9)

for i in ${gamma1[@]}
do
    python TFMVL.py --gamma $i
done
