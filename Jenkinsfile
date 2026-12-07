// ParkWise CI/CD on the developer laptop (macOS, Jenkins LTS installed with Homebrew).
// Every branch: lint -> tests -> build images -> container check.
// main only:    terraform apply -> smoke test -> evaluation report.
// (Use a Multibranch Pipeline job; in a plain Pipeline job BRANCH_NAME is unset and every stage runs.)
// The laptop is not reachable from GitHub, so Jenkins polls the repository instead of using webhooks.

pipeline {
  agent any

  triggers {
    pollSCM('H/2 * * * *')
  }

  parameters {
    choice(name: 'LLM_PROVIDER', choices: ['ollama', 'gemini', 'openai'], description: 'Default LLM of the deployed API')
    booleanParam(name: 'RUN_E2E_EVAL', defaultValue: false,
                 description: 'Also run the slow end-to-end evaluation with a real LLM')
    string(name: 'E2E_PROVIDERS', defaultValue: 'ollama openai',
           description: 'LLMs for the end-to-end evaluation, space-separated: ollama gemini openai')
    string(name: 'OPENAI_MODEL', defaultValue: 'gpt-4.1-mini',
           description: 'OpenAI model that ANSWERS questions (deployed API and end-to-end evaluation)')
    string(name: 'E2E_JUDGE', defaultValue: 'openai:gpt-4.1-mini',
           description: 'LLM that GRADES the answers, provider:model (e.g. openai:gpt-4.1). Empty = rule-based scoring only. '
                        + 'Tip: a judge different from the answering models is fairer.')
  }

  options {
    timestamps()
    disableConcurrentBuilds()
    buildDiscarder(logRotator(numToKeepStr: '20'))
    timeout(time: 60, unit: 'MINUTES')
  }

  environment {
    // Homebrew (Apple Silicon) + Rancher Desktop's docker CLI (~/.rd/bin)
    PATH = "${env.HOME}/.rd/bin:/opt/homebrew/bin:/usr/local/bin:${env.PATH}"
    TF_DIR = 'infra/terraform'
    TF_STATE = "${env.HOME}/.parkwise/terraform.tfstate"
    API_URL = 'http://localhost:8000'
  }

  stages {
    stage('Setup') {
      steps {
        script {
          env.IMAGE_TAG = sh(returnStdout: true, script: 'git rev-parse --short=8 HEAD').trim()
          currentBuild.displayName = "#${env.BUILD_NUMBER} ${env.IMAGE_TAG}"
        }
        sh '''
          python3.11 -m venv .venv
          . .venv/bin/activate
          pip install -q --upgrade pip
          pip install -q -e ".[dev]"
          python -c "import en_core_web_sm" 2>/dev/null || python -m spacy download en_core_web_sm
        '''
      }
    }

    stage('Lint') {
      steps {
        sh '. .venv/bin/activate && ruff check src tests ui'
      }
    }

    stage('Unit tests') {
      steps {
        sh '. .venv/bin/activate && mkdir -p reports && pytest --junitxml=reports/junit.xml'
      }
      post {
        always { junit 'reports/junit.xml' }
      }
    }

    stage('Build images') {
      // Every branch builds the images (catches Dockerfile/dependency problems before merging).
      // Only main also moves the :latest tag; feature-branch images are tagged with the commit SHA only.
      steps {
        sh '''
          docker build -f docker/api.Dockerfile -t parkwise-api:${IMAGE_TAG} .
          docker build -f docker/ui.Dockerfile  -t parkwise-ui:${IMAGE_TAG} .
          if [ -z "${BRANCH_NAME:-}" ] || [ "${BRANCH_NAME}" = "main" ]; then
            docker tag parkwise-api:${IMAGE_TAG} parkwise-api:latest
            docker tag parkwise-ui:${IMAGE_TAG}  parkwise-ui:latest
          fi
        '''
      }
    }

    stage('Container check') {
      // Every branch: start the new API image next to a throwaway Weaviate and run the smoke test,
      // so start-up problems (missing package, client/server version mismatch) fail BEFORE merge/deploy.
      steps {
        sh 'scripts/container_check.sh ${IMAGE_TAG} 18000'
      }
    }

    stage('Deploy (Terraform)') {
      when { expression { return !env.BRANCH_NAME || env.BRANCH_NAME == 'main' } }
      steps {
        withCredentials([
          string(credentialsId: 'gemini-api-key', variable: 'TF_VAR_google_api_key'),
          string(credentialsId: 'openai-api-key', variable: 'TF_VAR_openai_api_key'),
          string(credentialsId: 'parkwise-admin-token', variable: 'TF_VAR_admin_token'),
        ]) {
          sh '''
            mkdir -p "$(dirname "$TF_STATE")"
            terraform -chdir=$TF_DIR init -input=false -backend-config="path=$TF_STATE"
            terraform -chdir=$TF_DIR apply -auto-approve -input=false \
              -var image_tag=${IMAGE_TAG} -var llm_provider=${LLM_PROVIDER} -var openai_model=${OPENAI_MODEL}
          '''
        }
      }
    }

    stage('Smoke test') {
      when { expression { return !env.BRANCH_NAME || env.BRANCH_NAME == 'main' } }
      steps {
        withCredentials([string(credentialsId: 'parkwise-admin-token', variable: 'ADMIN_TOKEN')]) {
          sh 'MAILPIT_URL=http://localhost:8025 scripts/smoke_test.sh $API_URL'
        }
      }
    }

    stage('Evaluation') {
      when { expression { return !env.BRANCH_NAME || env.BRANCH_NAME == 'main' } }
      steps {
        // Offline metrics against the deployed Weaviate with the real embedding model (Ollama on the host).
        sh '''
          . .venv/bin/activate
          python -m parkwise.evaluation.run --backend weaviate --embeddings ollama \
            --out reports/eval --min-recall-at-5 0.6
        '''
      }
    }

    stage('End-to-end evaluation') {
      when { expression { return params.RUN_E2E_EVAL && (!env.BRANCH_NAME || env.BRANCH_NAME == 'main') } }
      steps {
        withCredentials([
          string(credentialsId: 'gemini-api-key', variable: 'GOOGLE_API_KEY'),
          string(credentialsId: 'openai-api-key', variable: 'OPENAI_API_KEY'),
        ]) {
          sh '''
            . .venv/bin/activate
            python -m parkwise.evaluation.run --backend weaviate --embeddings ollama \
              --providers ${E2E_PROVIDERS} ${E2E_JUDGE:+--judge $E2E_JUDGE} --out reports/eval-e2e
            python scripts/loadtest.py --url $API_URL --users 4 --requests 40 --out reports/eval-e2e/loadtest.json
          '''
        }
      }
    }
  }

  post {
    always {
      archiveArtifacts artifacts: 'reports/**', allowEmptyArchive: true
    }
    success {
      script {
        if (!env.BRANCH_NAME || env.BRANCH_NAME == 'main') {
          echo "Deployed ${env.IMAGE_TAG}: UI http://localhost:8501  API http://localhost:8000/docs"
        } else {
          echo "Branch ${env.BRANCH_NAME}: lint and tests passed (deployment runs only on main)."
        }
      }
    }
  }
}
