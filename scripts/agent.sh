# /bin/sh
#PJM -L rscgrp=regular-a
#PJM -L node=1
#PJM -L elapse=01:00:00
#PJM -g gn41
#PJM -o /work/gn41/n41000/llm/std.out
#PJM -e /work/gn41/n41000/llm/std.err
#
#PJM -N mpi4


OPENAI_TOKEN=$( cat .openai )
OPENAI_ORGANIZATION=$( cat .openai_organization )

#MODEL_NAME="gpt-4o-2024-08-06"
MODEL_NAME="o3-2025-04-16"
TEMPERATURE="0"
LLM_K=20
AGENT="codex"
PARALLEL_METHOD="mpi"
JSON_FILE=${AGENT}_${MODEL_NAME}_${PARALLEL_METHOD}_temp${TEMPERATURE}_at${LLM_K}.json
CSV_FILE=${AGENT}_${MODEL_NAME}_${PARALLEL_METHOD}_temp${TEMPERATURE}_at${LLM_K}.csv
echo $JSON_FILE


python3 generate/generate-agent.py \
    --agent=${AGENT} \
    --model=${MODEL_NAME} \
    --prompts=prompts/test.json \
    --prompt-type=with_make \
    --output=results/generated_code_json/${JSON_FILE} \
    --num-samples-per-prompt=${LLM_K} \
    --temperature=${TEMPERATURE} \
    --api-key=${OPENAI_TOKEN} \
    --openai-organization=${OPENAI_ORGANIZATION} \
    --max-requests-per-second=60


#--prompts=prompts/generate-prompts-mpi-serial.json \

cd drivers
python3 run-all.py ../results/generated_code_json/${JSON_FILE} \
    --output ../results/run_results/${JSON_FILE} \
    --launch-configs launch-configs.json \
    --log-runs \
    --overwrite \
    --yes-to-all \
    --include-models ${PARALLEL_METHOD} serial \
    --log-build-errors \
    --log-runs \
    --early-exit-runs \
    --log DEBUG \
    --run-timeout 120
cd ..


cd analysis
python3 create-dataframe.py ../results/run_results/${JSON_FILE} -o ../results/analysis_csv/${CSV_FILE}
cd ..
echo "complete"