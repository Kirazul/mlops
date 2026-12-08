// Jenkinsfile : le pipeline est décrit dans un fichier versionné
pipeline {
    // agent any : s'exécuter sur n'importe quel agent disponible
    agent any

    options {
        timestamps()                  // horodater chaque ligne du journal
        disableConcurrentBuilds()     // jamais deux builds simultanés par branche
    }

    stages {
        stage('Installer') {
            steps {
                // on appelle directement les programmes du venv (inutile de l'activer)
                sh 'python3 -m venv venv'
                sh 'venv/bin/pip install -r requirements.txt -r requirements-dev.txt'
            }
        }

        stage('Entrainer') {
            steps {
                sh 'venv/bin/python entrainer_ci.py'
            }
        }

        stage('Tests') {
            steps {
                // --junitxml : écrire un rapport lisible par Jenkins
                sh 'venv/bin/pytest test_ci.py -v --junitxml=rapport.xml'
            }
            post {
                // always : publier le rapport même si un test a échoué
                always {
                    junit 'rapport.xml'
                }
            }
        }

        stage('Image Docker') {
            steps {
                // BUILD_NUMBER : numéro du build, fourni par Jenkins
                sh 'docker build -t churn-api:$BUILD_NUMBER .'
            }
        }

        stage('Publier sur GHCR') {
            // when : publier depuis develop et depuis les branches de TP (tp*)
            when { anyOf { branch 'develop'; branch 'tp*' } }
            steps {
                // withCredentials : injecte « github-pat » sans l'afficher
                withCredentials([usernamePassword(credentialsId: 'github-pat',
                                                  usernameVariable: 'GH_USER',
                                                  passwordVariable: 'GH_TOKEN')]) {
                    sh '''
                        echo "$GH_TOKEN" | docker login ghcr.io -u "$GH_USER" --password-stdin
                        # develop : jenkins-<n> ; branche de TP : jenkins-<branche>-<n>
                        if [ "$BRANCH_NAME" = "develop" ]; then TAG=jenkins-$BUILD_NUMBER; else TAG=jenkins-$BRANCH_NAME-$BUILD_NUMBER; fi
                        IMAGE=ghcr.io/$(echo "$GH_USER" | tr A-Z a-z)/churn-api:$TAG
                        docker tag churn-api:$BUILD_NUMBER $IMAGE
                        docker push $IMAGE
                    '''
                }
            }
            post {
                always {
                    sh 'docker logout ghcr.io'
                }
            }
        }
    }

    post {
        success { echo "Pipeline termine avec succes" }
        failure { echo "Pipeline en echec : ouvrez le journal de l'etape en rouge" }
    }
}
