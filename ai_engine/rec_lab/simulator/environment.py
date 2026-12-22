from ..bridge import decide


class Research:
    def reset(self,user:int,history:list,seed:int,horizon:int,mode:str,real:bool=False):
        if not 1<=horizon<=20 or mode not in ('replay','contextual'):
            raise ValueError('Scénario non pris en charge')
        self.user,self.history,self.seed,self.horizon,self.mode,self.real=user,list(history),seed,horizon,mode,real
        return list(self.history)

    def step(self,policy:str):
        if len(self.history)>=self.horizon:
            raise ValueError('Horizon atteint')
        decision=decide(self.real,policy,self.user,self.history,self.seed,self.mode)
        if decision:
            self.history.append(decision)
        return list(self.history),decision,len(self.history)>=self.horizon or not decision,False
