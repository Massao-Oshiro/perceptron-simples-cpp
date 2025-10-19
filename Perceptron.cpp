#include "Perceptron.hpp"

Perceptron::Perceptron(int num_entradas, int num_epocas, double learning_rate) : num_entradas(num_entradas), num_epocas(num_epocas), learning_rate(learning_rate) {
    this->bias = 0.f;
    this->pesos = vector<double>(num_entradas, 0);
}

Perceptron::~Perceptron() {}

const int Perceptron::ativacao(const double somatorio) const { return somatorio >= 0 ? 1 : 0; }

void Perceptron::fit(vector<vector<double>>& entrada, vector<double>& saida) {
    if(entrada[0].size() != num_entradas || entrada.size() != saida.size()) {
        throw runtime_error("erro com o tamanho dos parametros");
    }

    for(int epoca = 0; epoca < num_epocas; epoca++) {
        for(int i = 0; i < saida.size(); i++) {
            double somatorio = 0.f;
            for(int j = 0; j < num_entradas; j++) {
                somatorio += entrada[i][j] * pesos[j];
            }
            somatorio += bias;

            int y_pred = ativacao(somatorio);
            int erro = saida[i] - y_pred;

            for(int j = 0; j < num_entradas; j++) {
                pesos[j] += learning_rate * erro * entrada[i][j];
            }

            bias += learning_rate * erro;
        }
    }
}

const int Perceptron::predicao(const vector<double>& entrada) const {
    if(entrada.size() != num_entradas) {
        throw runtime_error("tamanho da entrada não corresponde ao numero de entradas do treinamento");
    }
    double somatorio = 0.f;
    for(int i = 0; i < num_entradas; i++) {
        somatorio += entrada[i] * pesos[i];
    }
    somatorio += bias;
    return ativacao(somatorio);
}

void Perceptron::mostrar_bias_pesos() {
    cout << "pesos: " << endl;
    for(int i = 0; i < num_entradas; i++) {
        cout << pesos[i] << " ";
    }
    cout << endl << "bias: " << bias << endl;
}