import scipy
#print("SciPy is at:", scipy.__file__)
import sys
import numpy as np
import pandas as pd
import yfinance as yf
import scipy                    
from scipy.optimize import minimize
import matplotlib.pyplot as plt
from itertools import product

#first we need to get historical stock prices, using yfinance we can doanload daily adjusted closing prices from Yahoo finance,
#the result is a table where each column is a stock and each row is the stock price for a day
"""tickers = ["AAPL","MSFT","TSLA"]
start = "2024-01-01"
end = "2025-01-01"
data = yf.download(tickers,start,end)["Close"]
returns = data.pct_change()#a vectorised method that calculated the percentage change for each column in one go as the percentage change = (Pt - P(t-1))P(t-1)

returns = returns.dropna()#removes the first row as that has Nan entry
daily_std = returns.std()#this gets us the daily standard deviation which is how much the price tends to fluctuate day upon day
annual_std = daily_std*(252**0.5)#this gets us the yearly standard dev as we are working with the yearly returns so we want to use the yearly standard dev.
yearlyReturns = (1+returns).prod()-1 #this calculates the decimal ratio/percentage that it has increased e.g. 20% increase will show as 1.2 this is calculated as a product of all the daily percentage changes
print(yearlyReturns)
print(annual_std)

####

n = len(tickers)#this is the number of stocks that we have
step = 0.05#this is the step size for the weight increments
weight_options = np.arange(0,1+step,step)

all_combinations = list(product(weight_options,repeat=n))#this finds all of the combinations of valid weight options

valid_combinations = [w for w in all_combinations if abs(sum(w)-1) < 1e-6]#this checks that the sum of the weights is equal to one

results = []
cov_matrix = returns.cov()*252
for w in valid_combinations:
  w = np.array(w)

  port_return = np.dot(w,yearlyReturns)

  port_vol = np.sqrt(np.dot(w.T,np.dot(cov_matrix,w)))#this finds the portfolio volatility
  
  sharpe = (port_return-0.02)/port_vol

  results.append((w,port_return,port_vol,sharpe))

#now I have all of my results and I just need to find the one with the largest sharpe ratio

best_portfolio = max(results, key=lambda x: x[3])
best_weights, best_return, best_vol,best_sharpe = best_portfolio
print(best_return)
print(best_vol)
print(best_sharpe)

# Example scatter plot of all portfolios
returnsoutput = [r[1] for r in results]
vols = [r[2] for r in results]
plt.scatter(vols, returnsoutput, c='blue', alpha=0.5)
plt.scatter(best_vol, best_return, c='red', marker='*', s=200)  # highlight best Sharpe
plt.xlabel('Volatility')
plt.ylabel('Return')
plt.show()
#the above code uses a brute force algorithm to find the efficiency frontier



#newstuff
expectedReturns = returns.mean()*252#gets the expected average annual return per asset not just the cumulative return

cov_matrix = returns.cov()*252 #annualized covariance matrix


####
#into the minimize function we don't pass in a single sharpe ratio number or cov matrix or yearlyReturns, we pass in functions that it computes at each step of the way
def portfolio_return(weights,returns):
  return np.dot(weights,returns)

def portfolio_volatility(weights,cov_matrix):
  return np.sqrt(np.dot(weights.T,np.dot(cov_matrix,weights)))

def neg_sharpe_ratio(weights,returns,cov_matrix,risk_free=0.02):
  returns = portfolio_return(weights,returns)
  volatility = portfolio_volatility(weights,cov_matrix)
  return -(returns-risk_free)/volatility

###Setup
n_assets = len(yearlyReturns)#number of assets we are using
x0 = np.ones(n_assets)/n_assets
bounds = [(0,1) for _ in range(n_assets)]
constraints = {'type': 'eq',
               'fun': lambda w: np.sum(w)-1}

#Optimize
result = minimize(fun = neg_sharpe_ratio,
                  x0 = x0,
                  args = (yearlyReturns,cov_matrix,0.02),
                  method = 'SLSQP',
                  bounds = bounds,
                  constraints = constraints)

optimal_weights = result.x
optimal_sharpe = -(result.fun)
optimal_return = np.dot(optimal_weights,yearlyReturns)
optimal_volatility = np.sqrt(np.dot(optimal_weights.T,np.dot(cov_matrix,optimal_weights)))
print(optimal_weights)
print(optimal_sharpe)
#now for these weights I should run 

Rmin = expectedReturns.min()
Rmax = expectedReturns.max()
num_points = 100
target_returns = np.linspace(Rmin,Rmax,num_points)
portfolios = []#data we want to record about each thing weights, Target Return, and corresponding minimum volatility

for R in target_returns:
  constraints = [
    {'type': 'eq', 'fun': lambda w: np.sum(w)-1},
    {'type': 'eq', 'fun': lambda w, target=R: np.dot(w,yearlyReturns)-target}
  ]
  result = minimize(fun = portfolio_volatility,
                    x0 = x0,
                    args = (cov_matrix,),
                    method = 'SLSQP',
                    bounds= bounds,
                    constraints = constraints)
  weights= result.x 
  volatility = result.fun
  portfolios.append((weights,R,volatility)) 
#print(portfolios)

returnsoutput = [r[1] for r in portfolios]
vols = [r[2] for r in portfolios]
plt.scatter(vols, returnsoutput, c='blue', alpha=0.5)
plt.scatter(optimal_volatility, optimal_return, c='red', marker='*', s=200)  # highlight best Sharpe
plt.xlabel('Volatility')
plt.ylabel('Return')
plt.show()"""

class PortfolioOptimizer:
  def __init__(self,tickers,start,end,risk_free_rate = 0.02):
    self.tickers = tickers
    self.start = start
    self.end = end
    self.risk_free_rate = risk_free_rate


    #here I need to get my variablese that I will use in my other functions
    #covariance matrix
    #my expected returns
    #to get these I need to firstly download all of my data and format it in the way that I want
    self.data = yf.download(self.tickers,self.start,self.end)["Close"]
    self.returns = self.data.pct_change().dropna()
    self.number_of_assets = len(self.tickers)

    self.expected_returns = self.returns.mean()*252
    self.cov_matrix = self.returns.cov()*252


  def portfolio_returns(self,weights):
    return np.dot(weights,self.expected_returns)
  
  def portfolio_volatility(self,weights):
    return np.sqrt(np.dot(weights.T,np.dot(self.cov_matrix ,weights)))
  
  def sharpe_ratio(self,weights):
    return ((self.portfolio_returns(weights)-self.risk_free_rate)/self.portfolio_volatility(weights))

  def brute_force_optimal_portfolio(self):
    
    step = 0.05

    weight_options = np.arange(0,1+step,step)

    all_combinations = list(product(weight_options,repeat=self.number_of_assets))#this finds all of the combinations of valid weight options

    valid_combinations = [w for w in all_combinations if abs(sum(w)-1) < 1e-6]#this checks that the sum of the weights is equal to one

    results = []
    for w in valid_combinations:
      weights = np.array(w)

      port_return = self.portfolio_returns(weights)

      port_vol = self.portfolio_volatility(weights)#this finds the portfolio volatility
      
      #sharpe = self.sharp_ratio(weights) optional extra but doesn't really add anything
      sharpe = (port_return - self.risk_free_rate)/port_vol

      results.append((weights,port_return,port_vol,sharpe))

    #now I have all of my results and I just need to find the one with the largest sharpe ratio

    self.brute_results = results
  
    self.best_brute_portfolio = max(self.brute_results, key=lambda x: x[3])

    best_weights, best_return, best_vol,best_sharpe = self.best_brute_portfolio

    self.plot_brute_force_portfolios(best_vol,best_return)

    return self.best_brute_portfolio

  def plot_brute_force_portfolios(self,best_vol,best_return):
    returnsoutput = [r[1] for r in self.brute_results]
    vols = [r[2] for r in self.brute_results]

    plt.scatter(vols, returnsoutput, c='blue', alpha=0.5, label = "Portfolios")
    plt.scatter(best_vol, best_return, c='red', marker='*', s=200,label = "Best Sharpe (Brute)")  # highlight best Sharpe
    plt.legend()
    plt.xlabel('Volatility')
    plt.ylabel('Return')
    plt.show()
    #the above code uses a brute force algorithm to find the efficiency frontier


  def find_optimal_portfolio(self):
    self.x0 = np.ones(self.number_of_assets)/self.number_of_assets
    self.bounds = [(0,1) for _ in range(self.number_of_assets)]
    constraints = {'type': 'eq',
                  'fun': lambda w: np.sum(w)-1}

    #Optimize
    result = minimize(fun = lambda w: -self.sharpe_ratio(w),
                      x0 = self.x0,
                      method = 'SLSQP',
                      bounds = self.bounds,
                      constraints = constraints)

    self.optimal_weights = result.x

    #self.optimal_sharpe = -(result.fun) we can do this or we can just recalculate the sharpe ratio which makes things more explicit for the OOP method

    self.optimal_sharpe = self.sharpe_ratio(self.optimal_weights)
    self.optimal_return = self.portfolio_returns(self.optimal_weights)
    
    self.optimal_volatility = self.portfolio_volatility(self.optimal_weights)
    
    self.plot_efficiency_frontier()

  def plot_efficiency_frontier(self):

    Rmin = self.expected_returns.min()
    Rmax = self.expected_returns.max()

    num_points = 100
    target_returns = np.linspace(Rmin,Rmax,num_points)
    portfolios = []#data we want to record about each thing weights, Target Return, and corresponding minimum volatility

    for R in target_returns:
      constraints = [
        {'type': 'eq', 'fun': lambda w: np.sum(w)-1},
        {'type': 'eq', 'fun': lambda w, target=R: np.dot(w,self.expected_returns)-target}
      ]
      result = minimize(fun = self.portfolio_volatility,
                        x0 = self.x0,
                        method = 'SLSQP',
                        bounds= self.bounds,
                        constraints = constraints)
      weights= result.x 
      volatility = result.fun
      portfolios.append((weights,R,volatility)) 
    
    self.frontier = portfolios

    self.plot_frontier()


  def plot_frontier(self):
    returnsoutput = [r[1] for r in self.frontier]
    vols = [r[2] for r in self.frontier]
    plt.scatter(vols, returnsoutput, c='blue', alpha=0.5, label = "Most efficient per return")
    plt.scatter(self.optimal_volatility, self.optimal_return, c='red', marker='*', s=200, label = "Optimal Sharpe Markowitz")  # highlight best Sharpe
    plt.legend()
    plt.xlabel('Volatility')
    plt.ylabel('Return')
    plt.show()


tickers = ["AAPL","MSFT","TSLA"]
optimizer = PortfolioOptimizer(tickers,start = "2024-01-01", end = "2025-01-01")

brute_force_portfolio = optimizer.brute_force_optimal_portfolio()

best_weights, best_return, best_vol,best_sharpe = brute_force_portfolio

#optimizer.plot_brute_force_portfolios()


optimal_portfolio = optimizer.find_optimal_portfolio()




#i get two different graphs for the brute force implementations because I use the cumulative vs expected returns on the normal and class one respectively


#I have used the last year's returns to calculate my yearly return but I was wondering if this it was better to use more years and find the average returns, this below summarises my findings
"""3. A hybrid approach

You can weight recent years more heavily than older years (e.g., exponential weighting) to balance stability and responsiveness.

Many portfolio managers do this for forecasting expected returns.

Rule of thumb:

If you want accurate historical performance, use all available data and compute the average annual return.

If you want current-year prediction, use just the last year.

For long-term portfolio optimization, averaging multiple years is generally safer and more robust."""
#then we need to calculate the returns and stats, we need average returns and our covariance matrix, this will be done using numpy


#then we need to simulate random portfolios, instead of advanced solvers, we can generate thousands of random portfolios


#then we need to find the efficient frontier - which is the front edge of all portfolios, and the portfolio of the highest return for any given amount of risk

#then we need to calculate the sharpe ratios using a risk free rate like 2%

#last step is to use matplotlib to plot everything

#We are doing a brute force method where we pick a number of random portfolios say 50,000
#for each portfolio, we generate random weights, numbers that sum to 1 and we computer the portfolio return, volatility and sharpe ration and then keep the portfolio with the highest shart ratio - issues fine for 3-10 assets but for 100 assets the number of possible weight combinations is enormous which is where quadratic programming makes things easier using the markowitz optimization problem.




#print("Python:", sys.version)
#print("Numpy:", np.__version__)
#print("Pandas:", pd.__version__)
#print("Scipy:", scipy.__version__) 
#print("YFinance:", yf.__version__)
