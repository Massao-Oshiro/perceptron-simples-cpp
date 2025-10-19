#pragma once
#include <iostream>
#include <vector>
#include <stdexcept>
using namespace std;

class Perceptron
{
private:
    const double learning_rate;
    vector<double> pesos;
    double bias;
    const int num_entradas;
    const int num_epocas;
public:
    Perceptron(const int num_entradas, const int num_epocas = 100, const double learning_rate = 0.1);
    ~Perceptron();
    const int ativacao(const double somatorio) const;
    void fit(vector<vector<double>>& entrada, vector<double>& saida);
    const int predicao(const vector<double>& entrada) const;
    void mostrar_bias_pesos();
};
